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
    ## Trade value evidence and CIF/FOB adjustment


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

# Internal name: (unit, definition)
VARIABLES = {
    ## ========================== STANDARD VARIABLES 12 ==========================

    ## Basic trade information
    "year": ("Year", "Calendar year of the bilateral trade observation."),
    "exporter_iso": ("Code", "Alphanumeric UN Comtrade geographic code of the exporting entity."),
    "importer_iso": ("Code", "Alphanumeric UN Comtrade geographic code of the importing entity."),
    "target_cmd": ("Code", "Six-digit Harmonized System commodity code, harmonized to the {target_hs} classification."),

    ## Trade Quantity
    "quantity_reconciled_kg": (
        "kg",
        "Reconciled bilateral trade quantity calculated using quantity "
        "reliability weights when both reporting-side quantities and weights "
        "are available. When only one reporting side provides a usable "
        "quantity, it is retained unchanged."
    ),
    "model_prediction_quantity_kg": ("kg", "Model-predicted bilateral trade quantity."),

    ## Trade Value
    "trade_value_reconciled_constant_usd": ("Constant USD", "Reconciled bilateral trade value, expressed in constant {reference_year} USD."),
    "model_prediction_value": ("Constant USD", "Model-predicted bilateral trade value, expressed in constant {reference_year} USD."),

    ## Model identifiers and deviation scores
    "validation_model_name": ("Text",
                                "Name of the model used to generate the quantity prediction. "
                                "Identifies either the selected primary model or the selected fallback "
                                "model used for unseen HS6 or HS4 categories when the primary model "
                                "is embedding-based. Missing when no prediction is available."
                            ),
    "value_validation_model_name": ("Text", "Name of the selected model for trade-value prediction."),
    "quantity_deviation_score": ("Score [0–1]",  "Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted quantity is relative "
        "to the model-specific calibration distribution within the predicted-quantity size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction."),
    "value_deviation_score": ("Score [0–1]", "Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted trade value is relative "
        "to the model-specific calibration distribution within the predicted-value size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction."),


    ## ========================== ENRICHED ADDITIONAL VARIABLES (35) ==========================

    ## Trade value evidence and CIF/FOB adjustment (6)

    "export_value_fob": ("Nominal USD", "Exporter-reported trade value on a free-on-board (FOB) basis."),
    "import_value_cif": ( "Nominal USD", "Importer-reported trade value on a cost, insurance and freight (CIF) basis."),
    "import_value_fob_corrected": ("Nominal USD",  "Estimated FOB-equivalent import value, calculated by dividing the importer-reported CIF value by the applied CIF/FOB conversion factor."),
    "cif_fob_factor_applied": ("Ratio", "Estimated ratio of CIF to FOB trade value. The import-side FOB-equivalent value is obtained by dividing the CIF value by this factor."),
    "cif_fob_factor_applied_source": ("Category",
                                    "Source of the applied CIF/FOB conversion factor. "
                                    "<br>**model_estimated:** Factor estimated using direct CIF/FOB evidence, supplemented by eligible mirror observations."
                                    "<br>**imputed:** Factor obtained through the subsequent CIF/FOB imputation procedure."),
    "imputation_method": (  "Category",
                            "Method used to impute a missing CIF/FOB conversion factor. Missing when no factor imputation was performed."
                            "<br>**local_direct:** Median of observed direct CIF/FOB factors for the same importer, HS6 product and year, excluding the target exporter."
                            "<br>**cross_importer_direct:** Median of observed direct CIF/FOB factors for the same HS6 product and year from other importers."
                            "<br>**local_mirror:** Median of eligible mirror-based CIF/FOB factors for the same importer, HS6 product and year, excluding the target exporter."
                            "<br>**historical_hs6:** Median of observed direct CIF/FOB factors for the same HS6 product from earlier years."
                            "<br>**same_year_hs4:** Median of observed direct CIF/FOB factors for other HS6 products within the same HS4 group and year."
                            "<br>**annual_direct:** Median of observed direct CIF/FOB factors across all products and trading entities in the same year."
                        ),


    ## Value reconciliation (4)
    "exporter_adjusted_weight": ("Ratio","Reliability-based weight assigned to the export-side FOB value during bilateral trade-value reconciliation, including an implicit zero where applicable."),
    "importer_adjusted_weight": ("Ratio","Reliability-based weight assigned to the import-side FOB-equivalent value during bilateral trade-value reconciliation, including an implicit zero where applicable."),
    "reconciliation_status": (
        "Category",
        "Describes the availability and treatment of reporting-side trade values during bilateral reconciliation."
        "<br>**bilateral_reconciled:** Both reporting sides provide usable FOB-basis values."
        "<br>**bilateral_reconciled_import_implicit_zero:** Exporter FOB value is usable; importer reports other imports that year but no value for this bilateral product. An implicit zero is used for the importer."
        "<br>**bilateral_reconciled_export_implicit_zero:** Importer FOB-equivalent value is usable; exporter reports other exports that year but no value for this bilateral product. An implicit zero is used for the exporter."
        "<br>**export_only:** Only the export-side FOB value is usable and is retained."
        "<br>**import_only:** Only the import-side FOB-equivalent value is usable and is retained."
        "<br>**not_eligible:** No usable reconciled trade value could be obtained."
    ),
    "reconciliation_method_applied": ("Category", 
                                      "Method applied to reconcile exporter and importer trade values."
                                     "<br>**reliability_weighted:** Reports are combined using annual country-direction reliability weights, including the 0.10 importer-weight adjustment."
                                     "<br>**export_report_retained:** The exporter FOB value is retained without bilateral averaging."
                                     "<br>**import_report_retained:** The importer FOB-equivalent value is retained without bilateral averaging."
                                     "<br>**no_usable_fob_basis_value:** No usable FOB-basis reconciliation result is available."),


    ## Reporting-side quantity evidence (5)
    "export_synchronized_quantity_kg": ("kg",  "Export-side quantity obtained through VACODA's quantity standardization and imputation procedures."),
    "import_synchronized_quantity_kg": ("kg", "Import-side quantity obtained through VACODA's quantity standardization and imputation procedures."),
    "export_synchronized_quantity_source": ("Category", "Source or estimation method used to obtain the export-side quantity.  " + QUANTITY_SOURCE_CATEGORIES),
    "import_synchronized_quantity_source": ("Category", "Source or estimation method used to obtain the import-side quantity. Uses the same categories as export_quantity_source."),
    "pair_uses_estimated_weight": ("Boolean",  "Indicates whether at least one reporting side uses a quantity estimated by UN Comtrade or imputed by VACODA."),

    ## Quantity reconciliation (4)
    "export_quantity_reliability_weight": (
                                            "Ratio",
                                            "Reliability-based weight assigned to the export-side quantity "
                                            "during bilateral quantity reconciliation."
                                        ),

    "import_quantity_reliability_weight": (
                                            "Ratio",
                                            "Reliability-based weight assigned to the import-side quantity "
                                            "during bilateral quantity reconciliation."
                                        ),
    "quantity_availability_case": ( "Category",
                                    "Availability of usable export-side and import-side quantity evidence."
                                    "<br>**both_quantity:** Usable quantities are available from both reporting sides."
                                    "<br>**export_only:** A usable quantity is available only from the export side."
                                    "<br>**import_only:** A usable quantity is available only from the import side."
                                    "<br>**no_quantity:** Neither reporting side provides a usable quantity."),
    "quantity_reconciliation_method": ("Category",
                                        "Method used to obtain the reconciled bilateral quantity."
                                        "<br>**quantity_reliability_weighted:** Export-side and import-side "
                                        "quantities are combined using normalized quantity reliability weights."
                                        "<br>**export_quantity_retained:** The sole usable export-side quantity is retained."
                                        "<br>**import_quantity_retained:** The sole usable import-side quantity is retained."
                                        "<br>**quantity_weights_unavailable:** Both quantities are available, "
                                        "but the reliability weights required for reconciliation are unavailable."
                                        "<br>**cif_fob_unresolved:** Quantity reconciliation is not performed "
                                        "because no usable FOB-basis trade value is available."
                                        "<br>**no_usable_quantity:** Neither reporting side provides a usable quantity."
                                    ),

    ## Unit-value references (3)

    "product_year_median_unit_value": (
        "Nominal USD/kg",
        "Reference unit value for the HS6 product and year, calculated as "
        "exp(median(ln(UV))) from pooled positive and finite export-side "
        "and import-side implied unit values. Both reporting-side unit "
        "values use the reconciled nominal trade value."
    ),

    "product_year_log_unit_value_mad": (
        "Log-scale",
        "Median absolute deviation of natural log unit values within the "
        "product-year reference population, calculated as "
        "median(abs(ln(UV) - median(ln(UV))))."
    ),

    "unit_value_reference_observations": (
        "Count",
        "Number of reporting-side unit-value observations contributing "
        "to the product-year reference population. A bilateral trade "
        "observation may contribute up to two unit values."
    ),


    ## Unit-value diagnostics (4)
    "trade_sync_uv_usd_per_kg": (
        "Nominal USD/kg",
        "Trade-derived unit value, calculated as V_nominal / Q_obs, "
        "where V_nominal is the reconciled nominal trade value and "
        "Q_obs is the reconciled bilateral quantity."
    ),

    "model_uv_usd_per_kg": (
        "Nominal USD/kg",
        "Model-implied unit value, calculated as V_nominal / Q_pred, "
        "where V_nominal is the reconciled nominal trade value and "
        "Q_pred is the model-predicted quantity."
    ),

    "trade_sync_uv_mad_distance": (
        "MAD units",
        "Distance of the trade-derived unit value from its product-year "
        "reference, calculated as abs(ln(UV_trade / UV_ref)) / MAD_ref."
    ),

    "model_uv_mad_distance": (
        "MAD units",
        "Distance of the model-implied unit value from its product-year "
        "reference, calculated as abs(ln(UV_model / UV_ref)) / MAD_ref."
    ),

    ## Model training and input eligibility (2)
    "training_selected": ("Boolean", "Indicates whether the observation was selected for quantity-model training."),
    "model_input_valid": ("Boolean", "Indicates whether the observation satisfies the input-validity requirements for the primary quantity-prediction model."),

    ## Model residuals

    "quantity_log_residual": ("Log-scale",
                            "Signed logarithmic discrepancy between observed and model-predicted "
                            "quantity, defined as ln(Q_obs / Q_pred), where both quantities are positive. "
                            "Positive values indicate that the observed quantity exceeds the model "
                            "prediction; negative values indicate that it falls below the prediction."
                        ),

    "quantity_abs_log_residual": ( "Log-scale",
                            "Absolute logarithmic quantity discrepancy, defined as abs(ln(Q_obs / Q_pred)). "
                            "Measures the magnitude of disagreement independently of direction; "
                            "zero indicates agreement. The corresponding multiplicative discrepancy "
                            "factor is exp(quantity_abs_log_residual)."
                        ),

    ## Model categorical support (4)
    "exporter_seen": ("Boolean", "Indicates whether the exporter was represented during model fitting."),
    "importer_seen": ("Boolean", "Indicates whether the importer was represented during model fitting."),
    "hs6_seen": ("Boolean", "Indicates whether the HS6 category was represented during model fitting."),
    "hs4_seen": ("Boolean", "Indicates whether the HS4 category was represented during model fitting."),

    ## Model type (1)
    "validation_model_type": (
        "Category",
        "Algorithm family of the model used to generate the quantity prediction. "
        "Identifies the selected primary model type or, when the primary model "
        "is embedding-based, the fallback model type used for unseen HS6 or HS4 "
        "categories. Missing when no prediction is available."
    ),
}

VARIABLE_GROUPS = {
    "1. Basic trade information": (
        "Identifiers of the bilateral trade observation.",
        [
            "year",
            "exporter_iso",
            "importer_iso",
            "target_cmd",
        ],
    ),

    "2. Trade value": (
        "Trade-value evidence, CIF/FOB adjustment, reconciliation "
        "and model predictions. Reliability-weighted value reconciliation "
        "is based on [Bremer et al. (2025)]"
        "(https://doi.org/10.1080/08853908.2024.2369306).",
        [
            "trade_value_reconciled_constant_usd",
            "model_prediction_value",
            "export_value_fob",
            "import_value_cif",
            "import_value_fob_corrected",
            "cif_fob_factor_applied",
            "cif_fob_factor_applied_source",
            "imputation_method",
            "exporter_adjusted_weight",
            "importer_adjusted_weight",
            "reconciliation_status",
            "reconciliation_method_applied",
        ],
    ),

    "3. Trade quantity": (
        "Reporting-side quantity evidence, standardization, "
        "imputation, bilateral reconciliation and model predictions.",
        [
            "quantity_reconciled_kg",
            "model_prediction_quantity_kg",
            "export_synchronized_quantity_kg",
            "import_synchronized_quantity_kg",
            "export_synchronized_quantity_source",
            "import_synchronized_quantity_source",
            "pair_uses_estimated_weight",
            "export_quantity_reliability_weight",
            "import_quantity_reliability_weight",
            "quantity_availability_case",
            "quantity_reconciliation_method",
        ],
    ),

    "4. Unit-value references and diagnostics": (
        "Trade-derived and model-implied unit values and "
        "their distances from the product reference distribution.",
        [
            "product_year_median_unit_value",
            "product_year_log_unit_value_mad",
            "unit_value_reference_observations",
            "trade_sync_uv_usd_per_kg",
            "model_uv_usd_per_kg",
            "trade_sync_uv_mad_distance",
            "model_uv_mad_distance",
        ],
    ),

    "5. Model information and diagnostics": (
        "Model identities, calibrated deviation scores, "
        "prediction residuals and training-related information.",
        [
            "validation_model_name",
            "value_validation_model_name",
            "validation_model_type",
            "quantity_deviation_score",
            "value_deviation_score",
            "quantity_log_residual",
            "quantity_abs_log_residual",
            "training_selected",
            "model_input_valid",
            "exporter_seen",
            "importer_seen",
            "hs6_seen",
            "hs4_seen",
        ],
    ),
}

def write_data_dictionary(
    *,
    columns: tuple[str, ...],
    public_names: dict[str, str],
    output_path: Path,
    title: str,
    reference_year: int,
    target_hs: str,
) -> Path:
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
            unit, definition = VARIABLES[column]
            definition = definition.format(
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
        grouped_columns = [
            column
            for _, (_, fields) in VARIABLE_GROUPS.items()
            for column in fields
        ]

        missing_from_groups = sorted(set(columns) - set(grouped_columns))

        duplicates = sorted(
            name for name, count in Counter(grouped_columns).items()
            if count > 1
        )

        if missing_from_groups or duplicates:
            raise ValueError(
                "Enriched dictionary schema mismatch:\n"
                f"  Missing from groups: {missing_from_groups}\n"
                f"  Duplicate group entries: {duplicates}"
            )


        for heading, (description, fields) in VARIABLE_GROUPS.items():
            fields = [field for field in fields if field in columns]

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
