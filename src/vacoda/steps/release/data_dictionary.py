"""
vacoda.steps.release.data_dictionary
-----------------------------------
Defines the data dictionary for VACODA release datasets, including variable names, units, definitions, and organization into categories. Provides a function to generate a Markdown-formatted data dictionary file for either the standard
"""
from pathlib import Path
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class VariableSpec:
    unit: str
    definition: str
    source: str
    group: str
    public_name: str | None = None


QUANTITY_SOURCE_CATEGORIES = (
    "<br>**quantity_alt_quantity_net_weight:** All three reported kilogram candidates agree exactly."
    "<br>**quantity_alt_quantity:** Reported primary and alternative kilogram quantities agree exactly."
    "<br>**quantity_net_weight:** Reported primary quantity and net weight agree exactly."
    "<br>**alt_quantity_net_weight:** Reported alternative quantity and net weight agree exactly."
    "<br>**quantity:** Primary quantity selected by reported-source precedence or estimated fallback."
    "<br>**alt_quantity:** Alternative quantity selected by reported-source precedence or estimated fallback."
    "<br>**net_weight:** Net weight selected by reported-source precedence or estimated fallback."
    "<br>**unavailable:** Reporting-side evidence exists, but no usable kilogram quantity could be obtained."
    "<br>**mixed:** Multiple quantity sources were combined during aggregation."
    "<br>**hs6_year_flow_median_unit_value:** Quantity imputed using the median log unit value for the same HS6 product, year and trade flow."
    "<br>**hs6_flow_temporal_median_unit_value:** Quantity imputed using the median log unit value for the same HS6 product and trade flow within two years before or after the target year."
    "<br>**hs6_adjusted_opposite_flow_median_unit_value:** Quantity imputed using the opposite-flow median log unit value for the same HS6 product and year, adjusted using historical differences between import and export median log unit values."
)

# Internal name: variable metadata (single source of truth)
VARIABLES: dict[str, VariableSpec] = {
    ## ========================== STANDARD VARIABLES 12 ==========================

    ## Basic trade information
    "year": VariableSpec(
        unit="Year",
        definition=("Calendar year of the bilateral trade observation."),
        source="key",
        group="basic",
    ),
    "exporter_iso": VariableSpec(
        unit="Code",
        definition=("Alphanumeric UN Comtrade geographic code of the exporting entity."),
        source="key",
        group="basic",
        public_name="exporter",
    ),
    "importer_iso": VariableSpec(
        unit="Code",
        definition=("Alphanumeric UN Comtrade geographic code of the importing entity."),
        source="key",
        group="basic",
        public_name="reporter",
    ),
    "target_cmd": VariableSpec(
        unit="Code",
        definition=("Six-digit Harmonized System commodity code, harmonized to the {target_hs} classification."),
        source="key",
        group="basic",
    ),

    ## Trade Quantity
    "quantity_reconciled_kg": VariableSpec(
        unit="kg",
        definition=("Reconciled bilateral trade quantity calculated using quantity "
            "reliability weights when both reporting-side quantities and weights "
            "are available. When only one reporting side provides a usable "
            "quantity, it is retained unchanged."),
        source="prepared",
        group="trade_quantity",
        public_name="quantity_obs_kg",
    ),
    "model_prediction_quantity_kg": VariableSpec(
        unit="kg",
        definition=("Model-predicted bilateral trade quantity."),
        source="inference",
        group="trade_quantity",
        public_name="quantity_pred_kg",
    ),

    ## Trade Value
    "trade_value_reconciled_constant_usd": VariableSpec(
        unit="Constant USD",
        definition=("Reconciled bilateral trade value, expressed in constant {reference_year} USD."),
        source="prepared",
        group="trade_value",
        public_name="value_obs_usd",
    ),
    "model_prediction_value": VariableSpec(
        unit="Constant USD",
        definition=("Model-predicted bilateral trade value, expressed in constant {reference_year} USD."),
        source="plausibility",
        group="trade_value",
        public_name="value_pred_usd",
    ),

    ## Model identifiers and deviation scores
    "validation_model_name": VariableSpec(
        unit="Text",
        definition=("Name of the model used to generate the quantity prediction. "
            "Identifies either the selected primary model or the selected fallback "
            "model used for unseen HS6 or HS4 categories when the primary model "
            "is embedding-based. Missing when no prediction is available."),
        source="inference",
        group="model",
        public_name="model_quantity",
    ),
    "value_validation_model_name": VariableSpec(
        unit="Text",
        definition=("Name of the selected model for trade-value prediction."),
        source="plausibility",
        group="model",
        public_name="model_value",
    ),
    "quantity_deviation_score": VariableSpec(
        unit="Score [0–1]",
        definition=("Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted quantity is relative "
            "to the model-specific calibration distribution within the predicted-quantity size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction."),
        source="plausibility",
        group="model",
    ),
    "value_deviation_score": VariableSpec(
        unit="Score [0–1]",
        definition=("Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted trade value is relative "
            "to the model-specific calibration distribution within the predicted-value size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction."),
        source="plausibility",
        group="model",
    ),


    ## ========================== ENRICHED ADDITIONAL VARIABLES (35) ==========================

    ## Trade value evidence and CIF/FOB adjustment (6)

    "export_value_fob": VariableSpec(
        unit="Nominal USD",
        definition=("Exporter-reported trade value on a free-on-board (FOB) basis."),
        source="prepared",
        group="trade_value",
    ),
    "import_value_cif": VariableSpec(
        unit="Nominal USD",
        definition=("Importer-reported trade value on a cost, insurance and freight (CIF) basis."),
        source="prepared",
        group="trade_value",
    ),
    "import_value_fob_corrected": VariableSpec(
        unit="Nominal USD",
        definition=("Estimated FOB-equivalent import value, calculated by dividing the importer-reported CIF value by the applied CIF/FOB conversion factor."),
        source="prepared",
        group="trade_value",
        public_name="import_value_fob",
    ),
    "cif_fob_factor_applied": VariableSpec(
        unit="Ratio",
        definition=("Estimated ratio of CIF to FOB trade value. The import-side FOB-equivalent value is obtained by dividing the CIF value by this factor."),
        source="prepared",
        group="trade_value",
        public_name="cif_fob_factor",
    ),
    "cif_fob_factor_applied_source": VariableSpec(
        unit="Category",
        definition=("Source of the applied CIF/FOB conversion factor. "
            "<br>**model_estimated:** Factor estimated using direct CIF/FOB evidence, supplemented by eligible mirror observations."
            "<br>**imputed:** Factor obtained through the subsequent CIF/FOB imputation procedure."),
        source="prepared",
        group="trade_value",
        public_name="cif_fob_factor_source",
    ),
    "imputation_method": VariableSpec(
        unit="Category",
        definition=("Method used to impute a missing CIF/FOB conversion factor. Missing when no factor imputation was performed."
            "<br>**local_direct:** Median of observed direct CIF/FOB factors for the same importer, HS6 product and year, excluding the target exporter."
            "<br>**cross_importer_direct:** Median of observed direct CIF/FOB factors for the same HS6 product and year from other importers."
            "<br>**local_mirror:** Median of eligible mirror-based CIF/FOB factors for the same importer, HS6 product and year, excluding the target exporter."
            "<br>**historical_hs6:** Median of observed direct CIF/FOB factors for the same HS6 product from earlier years."
            "<br>**same_year_hs4:** Median of observed direct CIF/FOB factors for other HS6 products within the same HS4 group and year."
            "<br>**annual_direct:** Median of observed direct CIF/FOB factors across all products and trading entities in the same year."),
        source="prepared",
        group="trade_value",
        public_name="cif_fob_imputation_method",
    ),


    ## Value reconciliation (4)
    "exporter_adjusted_weight": VariableSpec(
        unit="Ratio",
        definition=("Reliability-based weight assigned to the export-side FOB value during bilateral trade-value reconciliation, including an implicit zero where applicable."),
        source="prepared",
        group="trade_value",
        public_name="exporter_trade_weight",
    ),
    "importer_adjusted_weight": VariableSpec(
        unit="Ratio",
        definition=("Reliability-based weight assigned to the import-side FOB-equivalent value during bilateral trade-value reconciliation, including an implicit zero where applicable."),
        source="prepared",
        group="trade_value",
        public_name="importer_trade_weight",
    ),
    "reconciliation_status": VariableSpec(
        unit="Category",
        definition=("Describes the availability and treatment of reporting-side trade values during bilateral reconciliation."
            "<br>**bilateral_reconciled:** Both reporting sides provide usable FOB-basis values."
            "<br>**bilateral_reconciled_import_implicit_zero:** Exporter FOB value is usable; importer reports other imports that year but no value for this bilateral product. An implicit zero is used for the importer."
            "<br>**bilateral_reconciled_export_implicit_zero:** Importer FOB-equivalent value is usable; exporter reports other exports that year but no value for this bilateral product. An implicit zero is used for the exporter."
            "<br>**export_only:** Only the export-side FOB value is usable and is retained."
            "<br>**import_only:** Only the import-side FOB-equivalent value is usable and is retained."
            "<br>**not_eligible:** No usable reconciled trade value could be obtained."),
        source="prepared",
        group="trade_value",
    ),
    "reconciliation_method_applied": VariableSpec(
        unit="Category",
        definition=("Method applied to reconcile exporter and importer trade values."
            "<br>**reliability_weighted:** Reports are combined using annual country-direction reliability weights, including the 0.10 importer-weight adjustment."
            "<br>**export_report_retained:** The exporter FOB value is retained without bilateral averaging."
            "<br>**import_report_retained:** The importer FOB-equivalent value is retained without bilateral averaging."
            "<br>**no_usable_fob_basis_value:** No usable FOB-basis reconciliation result is available."),
        source="prepared",
        group="trade_value",
        public_name="reconciliation_method",
    ),


    ## Reporting-side quantity evidence (5)
    "export_synchronized_quantity_kg": VariableSpec(
        unit="kg",
        definition=("Export-side quantity obtained through VACODA's quantity standardization and imputation procedures."),
        source="prepared",
        group="trade_quantity",
        public_name="export_quantity_kg",
    ),
    "import_synchronized_quantity_kg": VariableSpec(
        unit="kg",
        definition=("Import-side quantity obtained through VACODA's quantity standardization and imputation procedures."),
        source="prepared",
        group="trade_quantity",
        public_name="import_quantity_kg",
    ),
    "export_synchronized_quantity_source": VariableSpec(
        unit="Category",
        definition=("Source or estimation method used to obtain the export-side quantity.  " + QUANTITY_SOURCE_CATEGORIES),
        source="prepared",
        group="trade_quantity",
        public_name="export_quantity_source",
    ),
    "import_synchronized_quantity_source": VariableSpec(
        unit="Category",
        definition=("Source or estimation method used to obtain the import-side quantity. Uses the same categories as export_quantity_source."),
        source="prepared",
        group="trade_quantity",
        public_name="import_quantity_source",
    ),
    "pair_uses_estimated_weight": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether at least one reporting side uses a quantity estimated by UN Comtrade or imputed by VACODA."),
        source="prepared",
        group="trade_quantity",
        public_name="uses_estimated_weight",
    ),

    ## Quantity reconciliation (4)
    "export_quantity_reliability_weight": VariableSpec(
        unit="Ratio",
        definition=("Reliability-based weight assigned to the export-side quantity "
            "during bilateral quantity reconciliation."),
        source="prepared",
        group="trade_quantity",
        public_name="exporter_quantity_weight",
    ),

    "import_quantity_reliability_weight": VariableSpec(
        unit="Ratio",
        definition=("Reliability-based weight assigned to the import-side quantity "
            "during bilateral quantity reconciliation."),
        source="prepared",
        group="trade_quantity",
        public_name="importer_quantity_weight",
    ),
    "quantity_availability_case": VariableSpec(
        unit="Category",
        definition=("Availability of usable export-side and import-side quantity evidence."
            "<br>**both_quantity:** Usable quantities are available from both reporting sides."
            "<br>**export_only:** A usable quantity is available only from the export side."
            "<br>**import_only:** A usable quantity is available only from the import side."
            "<br>**no_quantity:** Neither reporting side provides a usable quantity."),
        source="prepared",
        group="trade_quantity",
        public_name="quantity_availability",
    ),
    "quantity_reconciliation_method": VariableSpec(
        unit="Category",
        definition=("Method used to obtain the reconciled bilateral quantity."
            "<br>**quantity_reliability_weighted:** Export-side and import-side "
            "quantities are combined using normalized quantity reliability weights."
            "<br>**export_quantity_retained:** The sole usable export-side quantity is retained."
            "<br>**import_quantity_retained:** The sole usable import-side quantity is retained."
            "<br>**quantity_weights_unavailable:** Both quantities are available, "
            "but the reliability weights required for reconciliation are unavailable."
            "<br>**cif_fob_unresolved:** Quantity reconciliation is not performed "
            "because no usable FOB-basis trade value is available."
            "<br>**no_usable_quantity:** Neither reporting side provides a usable quantity."),
        source="prepared",
        group="trade_quantity",
        public_name="quantity_sync_method",
    ),

    ## Unit-value references (3)

    "product_year_median_unit_value": VariableSpec(
        unit="Nominal USD/kg",
        definition=("Reference unit value for the HS6 product and year, calculated as "
            "exp(median(ln(UV))) from pooled positive and finite export-side "
            "and import-side implied unit values. Both reporting-side unit "
            "values use the reconciled nominal trade value."),
        source="prepared",
        group="unit_value",
        public_name="reference_uv",
    ),

    "product_year_log_unit_value_mad": VariableSpec(
        unit="Log-scale",
        definition=("Median absolute deviation of natural log unit values within the "
            "product-year reference population, calculated as "
            "median(abs(ln(UV) - median(ln(UV))))."),
        source="prepared",
        group="unit_value",
        public_name="reference_log_uv_mad",
    ),

    "unit_value_reference_observations": VariableSpec(
        unit="Count",
        definition=("Number of reporting-side unit-value observations contributing "
            "to the product-year reference population. A bilateral trade "
            "observation may contribute up to two unit values."),
        source="prepared",
        group="unit_value",
        public_name="reference_observations",
    ),


    ## Unit-value diagnostics (4)
    "trade_sync_uv_usd_per_kg": VariableSpec(
        unit="Nominal USD/kg",
        definition=("Trade-derived unit value, calculated as V_nominal / Q_obs, "
            "where V_nominal is the reconciled nominal trade value and "
            "Q_obs is the reconciled bilateral quantity."),
        source="derived",
        group="unit_value",
        public_name="trade_uv_usd_per_kg",
    ),

    "model_uv_usd_per_kg": VariableSpec(
        unit="Nominal USD/kg",
        definition=("Model-implied unit value, calculated as V_nominal / Q_pred, "
            "where V_nominal is the reconciled nominal trade value and "
            "Q_pred is the model-predicted quantity."),
        source="derived",
        group="unit_value",
    ),

    "trade_sync_uv_mad_distance": VariableSpec(
        unit="MAD units",
        definition=("Distance of the trade-derived unit value from its product-year "
            "reference, calculated as abs(ln(UV_trade / UV_ref)) / MAD_ref."),
        source="derived",
        group="unit_value",
        public_name="trade_uv_mad_distance",
    ),

    "model_uv_mad_distance": VariableSpec(
        unit="MAD units",
        definition=("Distance of the model-implied unit value from its product-year "
            "reference, calculated as abs(ln(UV_model / UV_ref)) / MAD_ref."),
        source="derived",
        group="unit_value",
    ),

    ## Model training and input eligibility (2)
    "training_selected": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether the observation was selected for quantity-model training."),
        source="inference",
        group="model",
    ),
    "model_input_valid": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether the observation satisfies the input-validity requirements for the primary quantity-prediction model."),
        source="inference",
        group="model",
    ),

    ## Model residuals

    "quantity_log_residual": VariableSpec(
        unit="Log-scale",
        definition=("Signed logarithmic discrepancy between observed and model-predicted "
            "quantity, defined as ln(Q_obs / Q_pred), where both quantities are positive. "
            "Positive values indicate that the observed quantity exceeds the model "
            "prediction; negative values indicate that it falls below the prediction."),
        source="inference",
        group="model",
    ),

    "quantity_abs_log_residual": VariableSpec(
        unit="Log-scale",
        definition=("Absolute logarithmic quantity discrepancy, defined as abs(ln(Q_obs / Q_pred)). "
            "Measures the magnitude of disagreement independently of direction; "
            "zero indicates agreement. The corresponding multiplicative discrepancy "
            "factor is exp(quantity_abs_log_residual)."),
        source="inference",
        group="model",
    ),

    ## Model categorical support (4)
    "exporter_seen": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether the exporter was represented during model fitting."),
        source="inference",
        group="model",
    ),
    "importer_seen": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether the importer was represented during model fitting."),
        source="inference",
        group="model",
    ),
    "hs6_seen": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether the HS6 category was represented during model fitting."),
        source="inference",
        group="model",
    ),
    "hs4_seen": VariableSpec(
        unit="Boolean",
        definition=("Indicates whether the HS4 category was represented during model fitting."),
        source="inference",
        group="model",
    ),

    ## Model type (1)
    "validation_model_type": VariableSpec(
        unit="Category",
        definition=("Algorithm family of the model used to generate the quantity prediction. "
            "Identifies the selected primary model type or, when the primary model "
            "is embedding-based, the fallback model type used for unseen HS6 or HS4 "
            "categories. Missing when no prediction is available."),
        source="inference",
        group="model",
    ),
}

PUBLIC_COLUMN_NAMES = {
    name: spec.public_name or name
    for name, spec in VARIABLES.items()
}


VARIABLE_GROUPS = {
    "basic": (
        '1. Basic trade information',
        'Identifiers of the bilateral trade observation.',
    ),
    "trade_value": (
        '2. Trade value',
        'Trade-value evidence, CIF/FOB adjustment, reconciliation and model predictions. Reliability-weighted value reconciliation is based on [Bremer et al. (2025)](https://doi.org/10.1080/08853908.2024.2369306).',
    ),
    "trade_quantity": (
        '3. Trade quantity',
        'Reporting-side quantity evidence, standardization, imputation, bilateral reconciliation and model predictions.',
    ),
    "unit_value": (
        '4. Unit-value references and diagnostics',
        'Trade-derived and model-implied unit values and their distances from the product reference distribution.',
    ),
    "model": (
        '5. Model information and diagnostics',
        'Model identities, calibrated deviation scores, prediction residuals and training-related information.',
    ),
}


def write_data_dictionary(
    *,
    columns: tuple[str, ...],
    public_names: dict[str, str] | None = None,
    output_path: Path,
    title: str,
    reference_year: int,
    target_hs: str,
) -> Path:
    # Compatibility with the existing builder; registry is authoritative.
    if public_names is not None:
        mismatches = [
            name for name in columns
            if public_names.get(name, name) != PUBLIC_COLUMN_NAMES.get(name, name)
        ]
        if mismatches:
            raise ValueError(f"Public name mapping disagrees with registry: {mismatches}")
    public_names = PUBLIC_COLUMN_NAMES

    missing = set(columns) - VARIABLES.keys()

    if missing:
        raise ValueError(f"Missing variable definitions: {sorted(missing)}")

    public_columns = [
        public_names.get(column, column)
        for column in columns
    ]

    duplicates = [
        name for name, count in Counter(public_columns).items()
        if count > 1
    ]

    if duplicates:
        raise ValueError(
            f"Duplicate public column names: {duplicates}"
        )
    
    def make_table(fields):
        lines = [
            "| Variable | Unit / Type | Definition |",
            "|---|---|---|",
        ]

        for column in fields:
            name = public_names.get(column, column)
            spec = VARIABLES[column]
            unit = spec.unit
            definition = spec.definition.format(
                reference_year=reference_year,
                target_hs=target_hs,
            )
            lines.append(
                f"| `{name}` | {unit} | {definition} |"
            )

        return lines
    
    lines = [
        f"# {title}",
        "",
        "- Each row represents bilateral trade between an exporter and importer for one HS6 commodity and calendar year. "
        "Observations are uniquely identified by `year`, `exporter`, `reporter`, and `target_cmd`.",
        "",
        "- Geographic codes include ISO alpha-3 country codes and special UN Comtrade geographic identifiers. "
        "See the `Geographic codes` sheet in `docs/VACODA_reference_tables.xlsx` for their definitions.",
        "",
        f"- Commodity codes follow the {target_hs} classification. "
        "See the corresponding commodity reference sheet in `docs/VACODA_reference_tables.xlsx` for official UN Comtrade "
        "commodity descriptions.",
        "",
        f"**Variables: {len(columns)}**",
        "",
    ]

    if title == "VACODA — Standard Data Dictionary":
        lines.extend(make_table(columns))

    else:
        # Enriched dataset: variables organized into five categories
        invalid_groups = sorted(
            name for name in columns
            if VARIABLES[name].group not in VARIABLE_GROUPS
        )
        if invalid_groups:
            raise ValueError(f"Unknown documentation groups: {invalid_groups}")

        for group, (heading, description) in VARIABLE_GROUPS.items():
            fields = [
                name for name, spec in VARIABLES.items()
                if name in columns and spec.group == group
            ]

            if not fields:
                continue

            lines.extend([
                f"## {heading}",
                "",
                description,
                "",
                *make_table(fields),
                "",
            ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return output_path
