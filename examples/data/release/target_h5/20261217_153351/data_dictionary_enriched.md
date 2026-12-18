# VACODA — Enriched Data Dictionary

- Each row represents bilateral trade between an exporter and importer for one HS6 commodity and calendar year. Observations are uniquely identified by `year`, `exporter`, `reporter`, and `target_cmd`.

- Geographic codes include ISO alpha-3 country codes and special UN Comtrade geographic identifiers. See the `Geographic codes` sheet in `docs/VACODA_reference_tables.xlsx` for their definitions.

- Commodity codes follow the H5 classification. See the corresponding commodity reference sheet in `docs/VACODA_reference_tables.xlsx` for official UN Comtrade commodity descriptions.

**Variables: 47**

## 1. Basic trade information

Identifiers of the bilateral trade observation.

| Variable | Unit / Type | Definition |
|---|---|---|
| `year` | Year | Calendar year of the bilateral trade observation. |
| `exporter` | Code | Alphanumeric UN Comtrade geographic code of the exporting entity. |
| `reporter` | Code | Alphanumeric UN Comtrade geographic code of the importing entity. |
| `target_cmd` | Code | Six-digit Harmonized System commodity code, harmonized to the H5 classification. |

## 2. Trade value

Trade-value evidence, CIF/FOB adjustment, reconciliation and model predictions. Reliability-weighted value reconciliation is based on [Bremer et al. (2025)](https://doi.org/10.1080/08853908.2024.2369306).

| Variable | Unit / Type | Definition |
|---|---|---|
| `value_obs_usd` | Constant USD | Reconciled bilateral trade value, expressed in constant 2025 USD. |
| `value_pred_usd` | Constant USD | Model-predicted bilateral trade value, expressed in constant 2025 USD. |
| `export_value_fob` | Nominal USD | Exporter-reported trade value on a free-on-board (FOB) basis. |
| `import_value_cif` | Nominal USD | Importer-reported trade value on a cost, insurance and freight (CIF) basis. |
| `import_value_fob` | Nominal USD | Estimated FOB-equivalent import value, calculated by dividing the importer-reported CIF value by the applied CIF/FOB conversion factor. |
| `cif_fob_factor` | Ratio | Estimated ratio of CIF to FOB trade value. The import-side FOB-equivalent value is obtained by dividing the CIF value by this factor. |
| `cif_fob_factor_source` | Category | Source of the applied CIF/FOB conversion factor. <br>**model_estimated:** Factor estimated using direct CIF/FOB evidence, supplemented by eligible mirror observations.<br>**imputed:** Factor obtained through the subsequent CIF/FOB imputation procedure. |
| `cif_fob_imputation_method` | Category | Method used to impute a missing CIF/FOB conversion factor. Missing when no factor imputation was performed.<br>**local_direct:** Median of observed direct CIF/FOB factors for the same importer, HS6 product and year, excluding the target exporter.<br>**cross_importer_direct:** Median of observed direct CIF/FOB factors for the same HS6 product and year from other importers.<br>**local_mirror:** Median of eligible mirror-based CIF/FOB factors for the same importer, HS6 product and year, excluding the target exporter.<br>**historical_hs6:** Median of observed direct CIF/FOB factors for the same HS6 product from earlier years.<br>**same_year_hs4:** Median of observed direct CIF/FOB factors for other HS6 products within the same HS4 group and year.<br>**annual_direct:** Median of observed direct CIF/FOB factors across all products and trading entities in the same year. |
| `exporter_trade_weight` | Ratio | Reliability-based weight assigned to the export-side FOB value during bilateral trade-value reconciliation, including an implicit zero where applicable. |
| `importer_trade_weight` | Ratio | Reliability-based weight assigned to the import-side FOB-equivalent value during bilateral trade-value reconciliation, including an implicit zero where applicable. |
| `reconciliation_status` | Category | Describes the availability and treatment of reporting-side trade values during bilateral reconciliation.<br>**bilateral_reconciled:** Both reporting sides provide usable FOB-basis values.<br>**bilateral_reconciled_import_implicit_zero:** Exporter FOB value is usable; importer reports other imports that year but no value for this bilateral product. An implicit zero is used for the importer.<br>**bilateral_reconciled_export_implicit_zero:** Importer FOB-equivalent value is usable; exporter reports other exports that year but no value for this bilateral product. An implicit zero is used for the exporter.<br>**export_only:** Only the export-side FOB value is usable and is retained.<br>**import_only:** Only the import-side FOB-equivalent value is usable and is retained.<br>**not_eligible:** No usable reconciled trade value could be obtained. |
| `reconciliation_method` | Category | Method applied to reconcile exporter and importer trade values.<br>**reliability_weighted:** Reports are combined using annual country-direction reliability weights, including the 0.10 importer-weight adjustment.<br>**export_report_retained:** The exporter FOB value is retained without bilateral averaging.<br>**import_report_retained:** The importer FOB-equivalent value is retained without bilateral averaging.<br>**no_usable_fob_basis_value:** No usable FOB-basis reconciliation result is available. |

## 3. Trade quantity

Reporting-side quantity evidence, standardization, imputation, bilateral reconciliation and model predictions.

| Variable | Unit / Type | Definition |
|---|---|---|
| `quantity_obs_kg` | kg | Reconciled bilateral trade quantity calculated using quantity reliability weights when both reporting-side quantities and weights are available. When only one reporting side provides a usable quantity, it is retained unchanged. |
| `quantity_pred_kg` | kg | Model-predicted bilateral trade quantity. |
| `export_quantity_kg` | kg | Export-side quantity obtained through VACODA's quantity standardization and imputation procedures. |
| `import_quantity_kg` | kg | Import-side quantity obtained through VACODA's quantity standardization and imputation procedures. |
| `export_quantity_source` | Category | Source or estimation method used to obtain the export-side quantity.  <br>**quantity_alt_quantity_net_weight:** All three reported kilogram candidates agree exactly.<br>**quantity_alt_quantity:** Reported primary and alternative kilogram quantities agree exactly.<br>**quantity_net_weight:** Reported primary quantity and net weight agree exactly.<br>**alt_quantity_net_weight:** Reported alternative quantity and net weight agree exactly.<br>**quantity:** Primary quantity selected by reported-source precedence or estimated fallback.<br>**alt_quantity:** Alternative quantity selected by reported-source precedence or estimated fallback.<br>**net_weight:** Net weight selected by reported-source precedence or estimated fallback.<br>**unavailable:** Reporting-side evidence exists, but no usable kilogram quantity could be obtained.<br>**mixed:** Multiple quantity sources were combined during aggregation.<br>**hs6_year_flow_median_unit_value:** Quantity imputed using the median log unit value for the same HS6 product, year and trade flow.<br>**hs6_flow_temporal_median_unit_value:** Quantity imputed using the median log unit value for the same HS6 product and trade flow within two years before or after the target year.<br>**hs6_adjusted_opposite_flow_median_unit_value:** Quantity imputed using the opposite-flow median log unit value for the same HS6 product and year, adjusted using historical differences between import and export median log unit values. |
| `import_quantity_source` | Category | Source or estimation method used to obtain the import-side quantity. Uses the same categories as export_quantity_source. |
| `uses_estimated_weight` | Boolean | Indicates whether at least one reporting side uses a quantity estimated by UN Comtrade or imputed by VACODA. |
| `exporter_quantity_weight` | Ratio | Reliability-based weight assigned to the export-side quantity during bilateral quantity reconciliation. |
| `importer_quantity_weight` | Ratio | Reliability-based weight assigned to the import-side quantity during bilateral quantity reconciliation. |
| `quantity_availability` | Category | Availability of usable export-side and import-side quantity evidence.<br>**both_quantity:** Usable quantities are available from both reporting sides.<br>**export_only:** A usable quantity is available only from the export side.<br>**import_only:** A usable quantity is available only from the import side.<br>**no_quantity:** Neither reporting side provides a usable quantity. |
| `quantity_sync_method` | Category | Method used to obtain the reconciled bilateral quantity.<br>**quantity_reliability_weighted:** Export-side and import-side quantities are combined using normalized quantity reliability weights.<br>**export_quantity_retained:** The sole usable export-side quantity is retained.<br>**import_quantity_retained:** The sole usable import-side quantity is retained.<br>**quantity_weights_unavailable:** Both quantities are available, but the reliability weights required for reconciliation are unavailable.<br>**cif_fob_unresolved:** Quantity reconciliation is not performed because no usable FOB-basis trade value is available.<br>**no_usable_quantity:** Neither reporting side provides a usable quantity. |

## 4. Unit-value references and diagnostics

Trade-derived and model-implied unit values and their distances from the product reference distribution.

| Variable | Unit / Type | Definition |
|---|---|---|
| `reference_uv` | Nominal USD/kg | Reference unit value for the HS6 product and year, calculated as exp(median(ln(UV))) from pooled positive and finite export-side and import-side implied unit values. Both reporting-side unit values use the reconciled nominal trade value. |
| `reference_log_uv_mad` | Log-scale | Median absolute deviation of natural log unit values within the product-year reference population, calculated as median(abs(ln(UV) - median(ln(UV)))). |
| `reference_observations` | Count | Number of reporting-side unit-value observations contributing to the product-year reference population. A bilateral trade observation may contribute up to two unit values. |
| `trade_uv_usd_per_kg` | Nominal USD/kg | Trade-derived unit value, calculated as V_nominal / Q_obs, where V_nominal is the reconciled nominal trade value and Q_obs is the reconciled bilateral quantity. |
| `model_uv_usd_per_kg` | Nominal USD/kg | Model-implied unit value, calculated as V_nominal / Q_pred, where V_nominal is the reconciled nominal trade value and Q_pred is the model-predicted quantity. |
| `trade_uv_mad_distance` | MAD units | Distance of the trade-derived unit value from its product-year reference, calculated as abs(ln(UV_trade / UV_ref)) / MAD_ref. |
| `model_uv_mad_distance` | MAD units | Distance of the model-implied unit value from its product-year reference, calculated as abs(ln(UV_model / UV_ref)) / MAD_ref. |

## 5. Model information and diagnostics

Model identities, calibrated deviation scores, prediction residuals and training-related information.

| Variable | Unit / Type | Definition |
|---|---|---|
| `model_quantity` | Text | Name of the model used to generate the quantity prediction. Identifies either the selected primary model or the selected fallback model used for unseen HS6 or HS4 categories when the primary model is embedding-based. Missing when no prediction is available. |
| `model_value` | Text | Name of the selected model for trade-value prediction. |
| `quantity_deviation_score` | Score [0–1] | Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted quantity is relative to the model-specific calibration distribution within the predicted-quantity size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction. |
| `value_deviation_score` | Score [0–1] | Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted trade value is relative to the model-specific calibration distribution within the predicted-value size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction. |
| `training_selected` | Boolean | Indicates whether the observation was selected for quantity-model training. |
| `model_input_valid` | Boolean | Indicates whether the observation satisfies the input-validity requirements for the primary quantity-prediction model. |
| `quantity_log_residual` | Log-scale | Signed logarithmic discrepancy between observed and model-predicted quantity, defined as ln(Q_obs / Q_pred), where both quantities are positive. Positive values indicate that the observed quantity exceeds the model prediction; negative values indicate that it falls below the prediction. |
| `quantity_abs_log_residual` | Log-scale | Absolute logarithmic quantity discrepancy, defined as abs(ln(Q_obs / Q_pred)). Measures the magnitude of disagreement independently of direction; zero indicates agreement. The corresponding multiplicative discrepancy factor is exp(quantity_abs_log_residual). |
| `exporter_seen` | Boolean | Indicates whether the exporter was represented during model fitting. |
| `importer_seen` | Boolean | Indicates whether the importer was represented during model fitting. |
| `hs6_seen` | Boolean | Indicates whether the HS6 category was represented during model fitting. |
| `hs4_seen` | Boolean | Indicates whether the HS4 category was represented during model fitting. |
| `validation_model_type` | Category | Algorithm family of the model used to generate the quantity prediction. Identifies the selected primary model type or, when the primary model is embedding-based, the fallback model type used for unseen HS6 or HS4 categories. Missing when no prediction is available. |

