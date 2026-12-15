"""
vacoda.steps.release.reporting

Compact, evidence-led reporting for published VACODA Release datasets.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
import shutil
import pandas as pd
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vacoda.config.paths import get_figure_dir
from vacoda.config.steps.release import ReleaseConfig
from vacoda.utils.display import get_symbols, get_table_figure_layout
from vacoda.utils.markdown import insert_markdown_toc, markdown_image
from vacoda.utils.sql import sql_literal
from vacoda.visualization.relationships import plot_figure_pair, plot_figure_row
from vacoda.steps.release.build_release import PUBLIC_COLUMN_NAMES

## 
SIDECARS = (
    "journey",
    "availability",
    "model_usage",
    "missing_reasons",
    "missing_observations",
    "distributions",
    "annual_trade",
    "country_trade",
    "product_trade",
    "feature_distributions",
)

# Labels and summaries for vacoda stages
STAGE_LABELS = {
    "hs_sync": "HS Sync", 
    "quantity": "Quantity", 
    "cif_fob": "CIF/FOB",
    "trade_sync": "Trade Sync", 
    "value": "Value", 
    "validation_prepared": "Validation prepared",
    "validation_inference": "Validation inference",
    "validation_plausibility": "Validation plausibility",
    "release_enriched": "Release",
}
STAGE_SUMMARIES = {
    "ingestion": ("Ingest and prepare the source trade observations."),
    "hs_sync": ("Harmonize product classifications into the target HS revision."),
    "quantity": ("Standardize and prepare quantity evidence from reporting countries."),
    "cif_fob": ("Account for the CIF/FOB distinction in bilateral trade values."),
    "trade_sync": ("Reconcile bilateral trade values using reliability weights based on [Bremer et al. (2025)](#7-references), and synchronize bilateral quantities."),
    "value": ("Prepare the reconciled trade values in constant USD."),
    "validation_prepared": ("Prepare eligible and consistent observations for Validation."),
    "validation_inference": ("Generate model-based quantity and value predictions."),
    "validation_plausibility": ("Calculate quantity and value deviation scores using calibrated residual distributions."),
    "release_enriched": ("Publish audited quantity and value assessments."),
}

FIELD_LABELS = {
    # Quantity
    "quantity_reconciled_kg": "Observed quantity (kg)",
    "model_prediction_quantity_kg": "Predicted quantity (kg)",
    "quantity_deviation_score": "Quantity deviation score",

    # Value
    "trade_value_reconciled_constant_usd": "Observed value (constant USD)",
    "model_prediction_value": "Predicted value (constant USD)",
    "value_deviation_score": "Value deviation score",

    # Additional diagnostics
    "trade_sync_uv_usd_per_kg": "Observed unit value (USD/kg)",
    "model_uv_usd_per_kg": "Model unit value (USD/kg)",
    "quantity_abs_log_residual": "Absolute log quantity residual",
    "value_abs_log_residual": "Absolute log value residual",
}

REASON_LABELS = {
    "export_missing_and_import_corrected_missing": "Export missing; corrected import missing",
    "export_nonpositive": "Export value nonpositive",
    "export_missing_import_corrected_present": "Export missing; corrected import present (not necessarily usable)",
    "other_missing_reconciled_value": "Other missing-value cases",
    "source_not_provided": "CIF/FOB evidence not provided",
    "source_row_not_matched": "No matching CIF/FOB source observation",
}


def _require(label: str, path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{label} missing or empty: {path}")


def _fetch(con: duckdb.DuckDBPyConnection, path: Path) -> list[dict[str, Any]]:
    _require(path.name, path)
    result = con.execute(f"SELECT * FROM read_parquet({sql_literal(path)})")
    columns = [item[0] for item in result.description]
    return [dict(zip(columns, values)) for values in result.fetchall()]


def _fmt(value: Any, *, year: bool = False, decimals: int = 2) -> str:
    if value is None:
        return "—"
    if year:
        return str(int(value))
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(headers: list[str], rows: list[tuple[Any, ...]]) -> list[str]:
    if not rows:
        return ["_No observations._"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(item) for item in row) + " |" for row in rows)
    return lines


def _save(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _plot_journey(journey: list[dict[str, Any]], path: Path) -> None:
    available = [r for r in sorted(journey, key=lambda x: x["stage_order"])
                 if r["stage_status"] == "read" and r["rows"] is not None]
    if not available:
        raise RuntimeError("No stages available for journey figure")
    names = [STAGE_LABELS.get(r["stage"], r["stage"]) for r in available]
    values = [int(r["rows"]) for r in available]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.46 * len(available) + 1)))
    bars = ax.barh(names[::-1], values[::-1])
    ax.set_xlabel("Rows at each stage (different grains; not a loss rate)")
    ax.ticklabel_format(axis="x", style="plain")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values[::-1]):
        ax.annotate(f"{value:,}", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlim(0, max(values) * 1.28)
    _save(fig, path)


def _plot_annual_coverage(
    annual: list[dict[str, Any]],
    path: Path,
) -> None:
    rows = sorted(annual, key=lambda r: r["year"])

    years = [int(r["year"]) for r in rows]

    series = (
        ("observed_quantity_rows", "Observed quantity"),
        ("predicted_quantity_rows", "Predicted quantity"),
        ("observed_value_rows", "Observed value"),
        ("predicted_value_rows", "Predicted value"),
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for field, label in series:
        values = [
            100.0 * r[field] / r["standard_rows"]
            if r["standard_rows"] else 0.0
            for r in rows
        ]

        ax.plot(years, values, marker="o", label=label)

    ax.set_xlabel("Year")
    ax.set_ylabel("Coverage (% of annual Release rows)")
    ax.set_xticks(years)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", ncol=2)

    _save(fig, path)


def _plot_annual_trade(rows: list[dict[str, Any]], path: Path) -> None:
    data = sorted(rows, key=lambda r: r["year"])
    years = [int(r["year"]) for r in data]
    values = [
        float(r["total_trade_value_constant_usd"] or 0) / 1e9
        for r in data
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(years, values, marker="o", linewidth=2)
    ax.set(xlabel="Year", ylabel="Published trade value (constant USD billions)")
    ax.set_xticks(years)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def _plot_country_trade(rows: list[dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, role in zip(axes, ("exporter", "importer")):
        data = sorted(
            (r for r in rows if r["role"] == role),
            key=lambda r: r["total_trade_value_constant_usd"],
            reverse=True,
        )[:10]
        names = [r["iso3"] or "Unknown" for r in data][::-1]
        shares = [float(r["share_of_total_value_pct"]) for r in data][::-1]
        ax.barh(names, shares)
        ax.set_title(f"Leading {role}s")
        ax.set_xlabel("Share of published trade value (%)")
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    _save(fig, path)


def _plot_product_trade(rows: list[dict[str, Any]], path: Path) -> None:
    data = sorted(
        (r for r in rows if r["level"] == "hs2"),
        key=lambda r: r["total_trade_value_constant_usd"],
        reverse=True,
    )
    names = [str(r["product_code"]) for r in data][::-1]
    shares = [float(r["share_of_total_value_pct"]) for r in data][::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = range(len(names))
    ax.barh(positions, shares)
    ax.set_yticks(list(positions), labels=names)
    ax.set(xlabel="Share of published trade value (%)", ylabel="HS2 chapter")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, path)

def _plot_hs4_trade(
    rows: list[dict[str, Any]],
    path: Path,
) -> list[Path]:
    data = sorted(
        (r for r in rows if r["level"] == "hs4"),
        key=lambda r: r["total_trade_value_constant_usd"],
        reverse=True,
    )

    if not data:
        raise RuntimeError("No HS4 product composition data available.")

    batch_size = 25
    paths = []

    for start in range(0, len(data), batch_size):
        batch = data[start:start + batch_size]

        names = [str(r["product_code"]) for r in batch][::-1]
        shares = [float(r["share_of_total_value_pct"]) for r in batch][::-1]

        part = start // batch_size + 1
        part_path = path.with_name(f"{path.stem}_part{part}{path.suffix}")

        fig, ax = plt.subplots(figsize=(8, 10))

        positions = range(len(names))
        ax.barh(positions, shares, height=0.75)
        ax.set_yticks(list(positions), labels=names)

        ax.tick_params(axis="y", labelsize=13)
        ax.tick_params(axis="x", labelsize=12)

        ax.set_xlabel(
            "Share of published trade value (%)",
            fontsize=13,
        )
        ax.set_ylabel(
            "HS4 product group",
            fontsize=13,
        )

        ax.set_title(
            f"HS4 product groups — ranks {start + 1}–{start + len(batch)}",
            fontsize=14,
        )

        ax.set_xlim(0, max(shares) * 1.08)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

        part_path.parent.mkdir(parents=True, exist_ok=True)

        fig.tight_layout()
        fig.savefig(
            part_path,
            format="svg",
            bbox_inches="tight",
        )
        plt.close(fig)

        paths.append(part_path)

    return paths


def _plot_prediction_profile(
    profile: dict[str, Any],
    path: Path,
    *,
    measurement: str,
    kind: str,
) -> bool:
    """Render diagnostics-computed percentiles; do not recalculate statistics."""
    import math

    if kind not in {"residual", "score"}:
        raise ValueError(f"Unknown prediction profile kind: {kind}")
    if not profile or not profile.get("usable_rows"):
        return False

    p05, p25, p50, p75, p95 = (
        float(profile[key]) for key in ("p05", "p25", "median", "p75", "p95")
    )
    if not all(math.isfinite(x) for x in (p05, p25, p50, p75, p95)):
        raise ValueError(f"Non-finite {measurement} {kind} percentiles")
    if not 0 <= p05 <= p25 <= p50 <= p75 <= p95:
        raise ValueError(f"Out-of-order {measurement} {kind} percentiles")

    is_residual = kind == "residual"
    if not is_residual and p95 > 1:
        raise ValueError(f"Deviation scores must be within [0, 1]: {measurement}")

    fig, ax = plt.subplots(figsize=(7, 3.5))

    # P05–P95: middle 90%; P25–P75: interquartile range.
    ax.hlines(0, p05, p95, color="#9AA6B2", linewidth=3, zorder=1)
    ax.hlines(0, p25, p75, color="#2878B5", linewidth=13, zorder=2)
    ax.scatter([p50], [0], color="#173F6B", s=100, zorder=4)
    ax.scatter(
        [p05, p95], [0, 0], marker="|", color="#D97732",
        s=300, linewidths=2, zorder=3,
    )

    percentiles = (
        (p05, "P05", -0.55),
        (p25, "P25", 0.40),
        (p50, "Median", -0.55),
        (p75, "P75", 0.40),
        (p95, "P95", -0.55),
    )
    for value, label, y_text in percentiles:
        if is_residual:
            factor = math.exp(value)
            detail = f"{value:.2f} (×{factor:.2f})"
        else:
            detail = f"{value:.2f}"
        ax.annotate(
            f"{label}\n{detail}", xy=(value, 0), xytext=(value, y_text),
            ha="center", va="center", fontsize=9,
            arrowprops=dict(arrowstyle="-", color="#ADB5BD", linewidth=0.8),
        )

    ax.set_ylim(-0.9, 0.75)
    ax.set_xlim(0, max(p95 * 1.15, 0.1) if is_residual else 1)
    ax.set_yticks([])

    if is_residual:
        symbol = "Q" if measurement == "Quantity" else "V"
        ax.set_title(f"{measurement} — absolute log residual", fontsize=12, pad=16)
        ax.set_xlabel(rf"$|\ln({symbol}_{{obs}}/{symbol}_{{pred}})|$")
        note = (
            "P05–P95: middle 90%  |  P25–P75: middle 50%  |  "
            "×: multiplicative discrepancy"
        )
    else:
        ax.set_title(f"{measurement} — calibrated deviation score", fontsize=12, pad=16)
        ax.set_xlabel("Deviation score (0 = central, 1 = extreme)")
        note = "P05–P95: middle 90%  |  P25–P75: middle 50%"

    ax.grid(axis="x", alpha=0.15)
    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, color="#666666")
    fig.subplots_adjust(bottom=0.25, top=0.82)
    _save(fig, path)
    return True


def build_release_report(
    *,
    cfg: ReleaseConfig,
    standard_path: Path,
    enriched_path: Path,
    audit_path: Path,
    diagnostics_path: Path,
    run_id: str,
    logger,
    force: bool = False,
) -> dict[str, Any]:
    """Write a concise Markdown Release report and diagnostic figures."""
    start = perf_counter()
    standard_path, enriched_path = Path(standard_path), Path(enriched_path)
    audit_path, diagnostics_path = Path(audit_path), Path(diagnostics_path)
    expected = {
        "standard":    cfg.product_path("release", release_id=run_id),
        "enriched":    cfg.enriched_path(release_id=run_id),
        "audit":       cfg.product_path("release_audit", release_id=run_id),
        "diagnostics": cfg.product_path("diagnostics", release_id=run_id),
    }

    for name, path in {"standard": standard_path, "enriched": enriched_path,
                       "audit": audit_path, "diagnostics": diagnostics_path}.items():
        if path != expected[name]:
            raise ValueError(f"Release {name} path does not match release identity: {path}")
        _require(name, path)
    standard_metadata = cfg.metadata_path(release_id=run_id)
    enriched_metadata = cfg.metadata_path(enriched=True, release_id=run_id)
    _require("standard metadata", standard_metadata)
    _require("enriched metadata", enriched_metadata)

    if not cfg.artifacts.enable:
        raise RuntimeError("Release reporting is required by the workflow")
    
    report_path = cfg.artifacts_path(run_id)
    latest_path = cfg.artifacts_latest_path()
    if report_path.exists() and not force:
        raise FileExistsError(f"Release report already exists: {report_path}")

    field_labels = FIELD_LABELS

    # Match Value reporting: central figure root / stage / target revision.
    figure_dir = get_figure_dir() / "release" / f"target_{cfg.scope.target_hs.lower()}"
    figure_paths = {
        "journey": figure_dir / f"{run_id}_processing_journey.png",
        "annual_coverage": figure_dir / f"{run_id}_annual_coverage.png",
        "quantity_residual": figure_dir / f"{run_id}_quantity_residual.png",
        "quantity_score": figure_dir / f"{run_id}_quantity_score.png",
        "value_residual": figure_dir / f"{run_id}_value_residual.png",
        "value_score": figure_dir / f"{run_id}_value_score.png",
        "annual_trade": figure_dir / f"{run_id}_annual_trade.png",
        "country_trade": figure_dir / f"{run_id}_country_trade.png",
        "product_trade": figure_dir / f"{run_id}_product_trade.png",
        "product_trade_hs4": figure_dir / f"{run_id}_product_trade_hs4.svg",
    }
    con = duckdb.connect()
    try:
        con.execute(f"PRAGMA threads={int(cfg.engine.threads)}")
        audit_records = _fetch(con, audit_path)
        if len(audit_records) != 1:
            raise RuntimeError("Release audit must contain one row")
        audit = audit_records[0]
        if (audit.get("run_id") != run_id 
                or audit.get("audit_passed") is not True):
            raise RuntimeError("Release reporting requires the successful matching audit")
        checks = [(k, v) for k, v in audit.items()
                  if k not in {"run_id", "audit_passed"} and isinstance(v, bool)]
        if any(not value for _, value in checks):
            raise RuntimeError("Release audit contains failed invariant checks")

        summary = _fetch(con, diagnostics_path)
        overall_rows = [r for r in summary if r["period_type"] == "all_years"]
        if len(overall_rows) != 1:
            raise RuntimeError("Expected exactly one all-years diagnostics row")
        overall = overall_rows[0]
        annual = sorted((r for r in summary if r["period_type"] == "year"),
                        key=lambda r: r["year"])
        sidecars = {
            name: _fetch(con, diagnostics_path.with_name(f"{diagnostics_path.stem}_{name}.parquet"))
            for name in SIDECARS
        }
        journey = sorted(sidecars["journey"], key=lambda r: r["stage_order"])
        availability = sidecars["availability"]
        model_usage = sorted(
            sidecars["model_usage"],
            key=lambda r: (
                r["target"],
                -r["prediction_rows"],
                str(r["model_name"] or ""),
                r["year"],
            ),
        )

        ## missing reasons
        reasons = sorted(sidecars["missing_reasons"], key=lambda r: (-r["rows"], r["reason"]))

        ## missing observations
        missing_observations = sorted(
        sidecars["missing_observations"],
        key=lambda r: (
                    r["year"],
                    str(r["exporter"]),
                    str(r["reporter"]),
                    str(r["hs6"]),
                ),
        )
        dist = [r for r in sidecars["distributions"] if r["period_type"] == "all_years"]
        annual_trade = sorted(sidecars["annual_trade"], key=lambda r: r["year"])
        country_trade = sidecars["country_trade"]
        product_trade = sidecars["product_trade"]
        feature_distributions = sidecars["feature_distributions"]
        lookup = {(r["stage"], r["field"]): r for r in availability}
        final_specs = (
            ("Observed quantity", "quantity_reconciled_kg"),
            ("Predicted quantity", "model_prediction_quantity_kg"),
            ("Observed value", "trade_value_reconciled_constant_usd"),
            ("Predicted value", "model_prediction_value"),
        )
        final_coverage = []
        for label, field in final_specs:
            item = lookup.get(("release_enriched", field))
            if item is None:
                raise RuntimeError(f"Release availability missing: {field}")
            final_coverage.append((label, item))


        # Verify that each model-usage population matches the published
        # prediction counts. Model names are not hard-coded.

        for target, expected_field in (
            ("quantity", "predicted_quantity_rows"),
            ("value", "predicted_value_rows"),
        ):
            actual = sum(
                int(row["prediction_rows"])
                for row in model_usage
                if row["target"] == target
            )

            expected = int(overall[expected_field])

            if actual != expected:
                raise RuntimeError(
                    f"{target.capitalize()} model-usage count mismatch: "
                    f"models={actual:,}, published={expected:,}"
                )

        # Every published observation must have a recognized assessment status.

        for target in ("quantity", "value"):
            scored_rows = int(overall[f"{target}_scored_rows"])
            published_rows = int(overall["standard_rows"])

            if scored_rows > published_rows:
                raise RuntimeError(
                    f"{target.capitalize()} scored rows exceed "
                    "the published population."
                )

        _plot_journey(journey, figure_paths["journey"])
        _plot_annual_coverage(annual, figure_paths["annual_coverage"])
        # Percentiles come exclusively from the diagnostics distributions sidecar.
        dist_by_field = {r["field"]: r for r in dist}
        profile_specs = {
            "quantity_residual": ("quantity_abs_log_residual", "Quantity", "residual"),
            "quantity_score": ("quantity_deviation_score", "Quantity", "score"),
            "value_residual": ("value_abs_log_residual", "Value", "residual"),
            "value_score": ("value_deviation_score", "Value", "score"),
        }
        profile_figures = {}
        for key, (field, measurement, kind) in profile_specs.items():
            profile = dist_by_field.get(field)
            if profile is None:
                raise RuntimeError(f"Release diagnostics missing distribution: {field}")
            created = _plot_prediction_profile(
                profile,
                figure_paths[key],
                measurement=measurement,
                kind=kind,
            )
            if not created:
                raise RuntimeError(f"No usable Release observations for: {field}")
            profile_figures[key] = created

        _plot_annual_trade(annual_trade, figure_paths["annual_trade"])
        _plot_country_trade(country_trade, figure_paths["country_trade"])
        _plot_product_trade(product_trade, figure_paths["product_trade"])

        if force:
            hs4_base = figure_paths["product_trade_hs4"]

            for old_path in hs4_base.parent.glob(
                f"{hs4_base.stem}_part*{hs4_base.suffix}"
            ):
                old_path.unlink()

        hs4_figure_paths = _plot_hs4_trade(
            product_trade,
            figure_paths["product_trade_hs4"],
        )

        n_checks = len(checks)
        
        decision = "PUBLISHED — AUDIT PASSED"

        lines: list[str] = [
            "# VACODA Release Report",
            "",
            f"**Decision:** {decision}  ",
            f"**Run ID:** `{run_id}`  ",
            f"**Release identity:** `{run_id}`  ",
            f"**Target HS:** {cfg.scope.target_hs}  ",
            f"**Years:** {cfg.scope.min_year}–{cfg.scope.max_year}  ",
            "**Generated (UTC):** "
            + datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "", 
            "__TOC__", 
            "",
            "## 1. Data Journey", 
            "",
            "### 1.1 Processing populations", 
            "",
            *_table(
                ["Stage", "Purpose", "Rows", "Source status"],
                [
                    (
                        STAGE_LABELS.get(r["stage"], r["stage"]),
                        STAGE_SUMMARIES.get(r["stage"], "Description unavailable"),
                        _fmt(r["rows"]),
                        r["stage_status"],
                    )
                    for r in journey
                ],
            ), 
            "",
            markdown_image("Processing populations", figure_paths["journey"], document_path=report_path), 
            "",
            "_HS Sync and Quantity are source-row populations; CIF/FOB and subsequent stages are bilateral observations. "
            "Filtering, aggregation and mirror pairing must not be interpreted as missing values._", 
            "",
            "### 1.2 Annual population",
            "",
            "**Column definitions**",
            "",
            "- **Year:** Calendar year associated with bilateral trade observations.",
            "",
            "- **Bilateral rows:** Published observations identified by year, "
            "exporter, importer, and product code (`target_cmd`).",
            "",
            "- **Observed quantity:** Records with an available reconciled trade quantity in kilograms.",
            "",
            "- **Predicted quantity:** Records with a model-predicted quantity in kilograms.",
            "",
            "- **Observed value:** Records with an available reconciled trade value in constant USD.",
            "",
            "- **Predicted value:** Records with a model-predicted trade value in constant USD.",
            "",
            *_table(
                [
                    "Year",
                    "Bilateral rows",
                    "Observed quantity",
                    "Predicted quantity",
                    "Observed value",
                    "Predicted value",
                ],
                [
                    (
                        _fmt(r["year"], year=True),
                        _fmt(r["standard_rows"]),
                        _fmt(r["observed_quantity_rows"]),
                        _fmt(r["predicted_quantity_rows"]),
                        _fmt(r["observed_value_rows"]),
                        _fmt(r["predicted_value_rows"]),
                    )
                    for r in annual
                ],
            ),
            "",
            "**Important:** Reconciled quantities and model predictions do not constitute "
            "independently verified physical shipment measurements.",
            "",
            "## 2. Availability and Missingness", 
            "",
            "### 2.1 Final dataset coverage",
            "",
            get_table_figure_layout(
                pd.DataFrame(
                    [
                        {
                            "Measure": label,
                            "Usable": _fmt(r["usable"]),
                            "Missing": _fmt(r["missing"]),
                            "Invalid": _fmt(r["nonpositive_or_invalid"]),
                            "Coverage": f'{r["coverage_pct"]:.2f}%',
                        }
                        for label, r in final_coverage
                    ]
                ),
                markdown_image(
                    "Annual data availability",
                    figure_paths["annual_coverage"],
                    document_path=report_path,
                    width=600,
                    height=300,
                ),
                table_width=42,
            ),
            "",
            "### 2.2 Missing reconciled trade values",
            "",
            *_table(
                ["Observed CIF/FOB evidence", "Rows"],
                [
                    (
                        REASON_LABELS.get(
                            r["reason"],
                            r["reason"].replace("_", " "),
                        ),
                        _fmt(r["rows"]),
                    )
                    for r in reasons
                ],
            ),
            "",
            *(
                [
                    "**Individual observations with missing values**",
                    "",
                    *_table(
                        [
                            "Year",
                            "Exporter",
                            "Reporter",
                            "HS6",
                            "Export FOB (USD)",
                            "Import CIF (USD)",
                            "Export quantity (kg)",
                            "Import quantity (kg)",
                        ],
                        [
                            (
                                str(r["year"]),
                                str(r["exporter"]),
                                str(r["reporter"]),
                                str(r["hs6"]),
                                "—" if r["export_value_fob"] is None
                                    else str(r["export_value_fob"]),
                                "—" if r["import_value_cif"] is None
                                    else str(r["import_value_cif"]),
                                "—" if r["export_quantity_kg"] is None
                                    else str(r["export_quantity_kg"]),
                                "—" if r["import_quantity_kg"] is None
                                    else str(r["import_quantity_kg"]),
                            )
                            for r in missing_observations
                        ],
                    ),
                    "",
                    "_A dash indicates missing source evidence; zero is a "
                    "reported zero value. Observations without a usable "
                    "FOB-basis trade value cannot be reconciled, leaving "
                    "their model inputs and predictions unavailable._",
                    "",
                ]
                if missing_observations
                else []
            ),
            "## 3. Model Predictions and Plausibility",
            "",
            "### 3.1 Prediction coverage",
            "",
            *_table(
                ["Measurement", "Observations"],
                [
                    ("Observed quantity", _fmt(overall["observed_quantity_rows"])),
                    ("Predicted quantity", _fmt(overall["predicted_quantity_rows"])),
                    ("Observed value", _fmt(overall["observed_value_rows"])),
                    ("Predicted value", _fmt(overall["predicted_value_rows"])),
                ],
            ),
            "",
            "### 3.2 Models used",
            "",
            "Model identities are read from the published Release dataset.",
            "",
            *_table(
                ["Target", "Year", "Model", "Predictions"],
                [
                    (
                        r["target"].capitalize(),
                        _fmt(r["year"], year=True),
                        r["model_name"] or "Unspecified",
                        _fmt(r["prediction_rows"]),
                    )
                    for r in model_usage
                ],
            ),
            "### 3.3 Quantity and value deviation scores",
            "",
            *_table(
                ["Assessment", "Scored observations", "Mean deviation score"],
                [
                    (
                        "Quantity",
                        _fmt(overall["quantity_scored_rows"]),
                        _fmt(overall["mean_quantity_deviation_score"], decimals=3),
                    ),
                    (
                        "Value",
                        _fmt(overall["value_scored_rows"]),
                        _fmt(overall["mean_value_deviation_score"], decimals=3),
                    ),
                ],
            ),
            "",
            "Deviation scores range from 0 to 1 and measure how unusual an observed "
            "quantity or value is relative to its model prediction. "
            "Scores are calculated using two-sided empirical residual distributions, "
            "calibrated separately for each prediction model and against observations "
            "with similar predicted magnitudes.",
            "",
            "Scores near 0 indicate typical agreement with the model prediction, "
            "while scores near 1 indicate unusually large deviations in either direction. "
            "Quantity and value are assessed separately.",
            "",
            "Scores and model identities are inherited from Validation; "
            "Release preserves them without recalculation.",
            "",
            "### 3.4 Prediction discrepancy and calibrated deviation",
            "",
            "**Quantity assessment**",
            "",
            "- The absolute log residual is defined as `|ln(Q_obs / Q_pred)|`, where Q is quantity in kilograms. "
            "It describes the magnitude of the multiplicative discrepancy. "
            "- The deviation score measures how unusual the signed residual is "
            "relative to the corresponding model-specific calibrated reference distribution.",
            "",
            plot_figure_pair(
                markdown_image(
                    "Absolute log quantity residual",
                    figure_paths["quantity_residual"],
                    document_path=report_path,
                    width=600,
                    height=300,
                ),
                markdown_image(
                    "Quantity deviation score",
                    figure_paths["quantity_score"],
                    document_path=report_path,
                    width=600,
                    height=300
                ),
            ),
            "",
            "**Value assessment**",
            "",
            "- The absolute log residual is defined as `|ln(V_obs / V_pred)|`, where V is trade value in constant USD. "
            "- The calibrated value deviation score assesses the extremeness "
            "of the signed residual relative to comparable model predictions.",
            "",
            plot_figure_pair(
                markdown_image(
                    "Absolute log value residual",
                    figure_paths["value_residual"],
                    document_path=report_path,
                    width=600,
                    height=300
                ),
                markdown_image(
                    "Value deviation score",
                    figure_paths["value_score"],
                    document_path=report_path,
                    width=600,
                    height=300
                ),
            ),
            "",
            "**Interpretation:** Absolute log residuals measure the magnitude "
            "of prediction discrepancies. Deviation scores are calibrated "
            "assessments on a 0–1 scale; they are not prediction accuracy percentages. "
            "Near-zero scores indicate central residuals, while scores near one "
            "indicate unusually extreme residuals.",
            "",
            "## 4. Exploring the Published Data", 
            "",
            "### 4.1 Trade evolution",
            "",
            get_table_figure_layout(
                pd.DataFrame(
                    [
                        {
                            "Year": _fmt(r["year"], year=True),
                            "Observations": _fmt(r["rows"]),
                            "Trade value (USD bn)": _fmt(
                                float(r["total_trade_value_constant_usd"] or 0) / 1e9
                            ),
                        }
                        for r in annual_trade
                    ]
                ),
                markdown_image(
                    "Annual trade value in constant USD",
                    figure_paths["annual_trade"],
                    document_path=report_path,
                    width=700,
                    height=420,
                ),
                table_width=38,
            ),
            "",
            "_Annual totals reflect the published product and country coverage; "
            "changes are not necessarily changes in total world trade._", 
            "",

            "### 4.2 Leading exporters and importers", 
            "",
            markdown_image(
                "Leading exporters and importers",
                figure_paths["country_trade"],
                document_path=report_path,
            ), 
            "",
            "### 4.3 Product composition",
            "",
            "The following figures summarize the distribution of published trade value "
            "across product classifications. HS2 represents broad chapters, while HS4 "
            "provides a more detailed breakdown into product groups.",
            "",
            "**All HS2 product groups**",
            "",
            markdown_image(
                "All HS2 chapters by constant-USD trade value",
                figure_paths["product_trade"],
                document_path=report_path,
            ),
            "",
            "**All HS4 product groups**",
            "",
            *[
                plot_figure_row(
                    *[
                        markdown_image(
                            f"HS4 product groups — Part {j + 1}",
                            hs4_figure_paths[j],
                            document_path=report_path,
                        )
                        for j in range(i, min(i + 4, len(hs4_figure_paths)))
                    ]
                )
                for i in range(0, len(hs4_figure_paths), 4)
            ],
            "",
            "",
            "### 4.4 Feature distributions", 
            "",
            *_table(
                ["Measure", "Usable", "P05", "Median", "P95", "P99"],
                [
                    (
                        field_labels.get(r["measure"], r["measure"]),
                        _fmt(r["usable_rows"]),
                        _fmt(r["p05"]),
                        _fmt(r["p50"]),
                        _fmt(r["p95"]),
                        _fmt(r["p99"]),
                    )
                    for r in feature_distributions
                ],
              ), 
            "",
            "_Quantiles for different measures need not refer to the same observations._", 
            "",
            "## 5. Publication and Integrity", 
            "",
            "### 5.1 Published products", 
            "",
            *_table(["Product", "Rows", "Columns"], [
                ("Standard", _fmt(overall["standard_rows"]), _fmt(len(cfg.schema.standard))),
                ("Enriched", _fmt(overall["enriched_rows"]), _fmt(len(cfg.schema.enriched))),
            ]), 
            "",
            f"**Audit:** passed · {n_checks} checks · 0 failed.",
            "",
            f"**Quantity predictions:** {_fmt(overall['predicted_quantity_rows'])}  ",
            f"**Value predictions:** {_fmt(overall['predicted_value_rows'])}",
            "",         
            "",
            "### 5.2 Published artifacts", 
            "",
            *_table(["Artifact", "Path"], [
                ("Standard", f"`{standard_path}`"),
                ("Enriched", f"`{enriched_path}`"),
                ("Standard metadata", f"`{standard_metadata}`"),
                ("Enriched metadata", f"`{enriched_metadata}`"),
                ("Audit", f"`{audit_path}`"),
                ("Diagnostics", f"`{diagnostics_path}`"),
                ("Figures", f"`{figure_dir}`"),
            ]), 
            "",
            "## 6. Interpretation and Limitations",
            "",
            "- VACODA combines harmonized trade observations, bilateral reconciliation, "
            "model-based quantity and value predictions, and calibrated plausibility assessments.",
            "",
            "- Observed quantities and values represent reconciled trade evidence, while "
            "model predictions provide additional statistical estimates. Neither constitutes "
            "independently verified shipment measurements.",
            "",
            "- Quantity and value deviations are assessed separately using model-specific "
            "empirical residual distributions. Higher scores indicate observations that "
            "are more unusual relative to their respective reference distributions.",
            "",
            "- Missing deviation scores indicate that an assessment was unavailable. "
            "Release preserves these missing values without assigning an artificial classification.",
            "",
            "- Model identities, predictions, and deviation scores are inherited from Validation. "
            "Release does not select or retrain models, or recalculate predictions or scores.",
            "",
            "- Detailed methodology and model evaluation remain documented in the upstream "
            "Validation reports. The Release audit establishes technical publication integrity, "
            "not ground-truth accuracy.",
            "",
            "## Appendix — Technical Reference", 
            "",
            "### A. Audit checks", 
            "",
            *_table(["Check", "Passed"], [
                (name.replace("_", " "), _fmt(value)) for name, value in checks
            ]), 
            "",
            "### B. Published schemas",
            "",
            f"**Standard dataset ({len(cfg.schema.standard)} columns)**",
            "",
            *[
                f"{i}. `{PUBLIC_COLUMN_NAMES.get(name, name)}`"
                for i, name in enumerate(cfg.schema.standard, start=1)
            ],
            "",
            f"**Enriched dataset — additional columns ({len(cfg.schema.enriched_additional)} columns)**",
            "",
            *[
                f"{i}. `{PUBLIC_COLUMN_NAMES.get(name, name)}`"
                for i, name in enumerate(cfg.schema.enriched_additional, start=1)
            ],
            "",
            f"The enriched dataset contains all {len(cfg.schema.standard)} standard columns "
            f"plus {len(cfg.schema.enriched_additional)} additional columns "
            f"({len(cfg.schema.enriched)} columns in total).",
            "",
            "## 7. References",
            "",
            "Bremer, T., Perger, J., & Schumacher, A. (2025). "
            "A Methodology to Correct and Harmonize International Trade "
            "Data in Mineral Resources. "
            "*The International Trade Journal, 39*(4), 371–395. "
            "[https://doi.org/10.1080/08853908.2024.2369306]"
            "(https://doi.org/10.1080/08853908.2024.2369306).",
            "",
        ]
        missing_stages = [r["stage"] for r in journey if r["stage_status"] != "read"]
        if missing_stages:
            lines.extend(["**Upstream stages not provided:** " + ", ".join(missing_stages), ""])
        insert_markdown_toc(lines, min_level=2, max_level=3)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = report_path.with_name(report_path.name + ".tmp")
        try:
            tmp.write_text("\n".join(lines), encoding="utf-8")
            _require("temporary Release report", tmp)
            tmp.replace(report_path)
        finally:
            tmp.unlink(missing_ok=True)
        latest_report_path = None
        if cfg.artifacts.write_latest:
            latest_path.parent.mkdir(parents=True, exist_ok=True)
            latest_tmp = latest_path.with_name(latest_path.name + ".tmp")
            try:
                shutil.copyfile(report_path, latest_tmp)
                latest_tmp.replace(latest_path)
            finally:
                latest_tmp.unlink(missing_ok=True)
            latest_report_path = latest_path

        logger.info("%s Release report created: %s", get_symbols("check"), report_path)
        logger.info("  Figures: %s", figure_dir)
        
        return {
            "status": "completed", 
            "run_id": run_id, 
            "release_id": run_id,
            "output_path": report_path, 
            "report_path": report_path,
            "latest_report_path": latest_report_path,
            "figure_paths": [
                path
                for key, path in figure_paths.items()
                if key != "product_trade_hs4"
                and (key not in profile_figures or profile_figures[key])
            ] + hs4_figure_paths,

            "figures": {
                **{
                    key: path
                    for key, path in figure_paths.items()
                    if key != "product_trade_hs4"
                    and (key not in profile_figures or profile_figures[key])
                },
                **{
                    f"product_trade_hs4_part{i}": path
                    for i, path in enumerate(hs4_figure_paths, start=1)
                },
            },
            "decision": decision, 
            "audit_passed": True,
            "n_rows": int(overall["standard_rows"]),
            "n_standard_rows": int(overall["standard_rows"]),
            # "n_fallback_prediction_rows": int(overall["fallback_prediction_rows"]),
            # "n_fallback_hs6_codes": int(overall["fallback_hs6_codes"]),
            # "n_imputed_value_rows": int(overall["imputed_value_rows"]),
            "n_failed_audit_checks": 0,
            "duration_seconds": perf_counter() - start,
        }
    finally:
        con.close()
