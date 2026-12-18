# VACODA — Standard Data Dictionary

- Each row represents bilateral trade between an exporter and importer for one HS6 commodity and calendar year. Observations are uniquely identified by `year`, `exporter`, `reporter`, and `target_cmd`.

- Geographic codes include ISO alpha-3 country codes and special UN Comtrade geographic identifiers. See the `Geographic codes` sheet in `docs/VACODA_reference_tables.xlsx` for their definitions.

- Commodity codes follow the H5 classification. See the corresponding commodity reference sheet in `docs/VACODA_reference_tables.xlsx` for official UN Comtrade commodity descriptions.

**Variables: 12**

| Variable | Unit / Type | Definition |
|---|---|---|
| `reporter` | Code | Alphanumeric UN Comtrade geographic code of the importing entity. |
| `exporter` | Code | Alphanumeric UN Comtrade geographic code of the exporting entity. |
| `year` | Year | Calendar year of the bilateral trade observation. |
| `target_cmd` | Code | Six-digit Harmonized System commodity code, harmonized to the H5 classification. |
| `quantity_pred_kg` | kg | Model-predicted bilateral trade quantity. |
| `quantity_obs_kg` | kg | Reconciled bilateral trade quantity calculated using quantity reliability weights when both reporting-side quantities and weights are available. When only one reporting side provides a usable quantity, it is retained unchanged. |
| `quantity_deviation_score` | Score [0–1] | Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted quantity is relative to the model-specific calibration distribution within the predicted-quantity size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction. |
| `value_pred_usd` | Constant USD | Model-predicted bilateral trade value, expressed in constant 2025 USD. |
| `value_obs_usd` | Constant USD | Reconciled bilateral trade value, expressed in constant 2025 USD. |
| `value_deviation_score` | Score [0–1] | Two-sided empirical score measuring how unusual the natural log ratio between observed and predicted trade value is relative to the model-specific calibration distribution within the predicted-value size group. Values near 0 indicate central residuals; values near 1 indicate extreme residuals in either direction. |
| `model_quantity` | Text | Name of the model used to generate the quantity prediction. Identifies either the selected primary model or the selected fallback model used for unseen HS6 or HS4 categories when the primary model is embedding-based. Missing when no prediction is available. |
| `model_value` | Text | Name of the selected model for trade-value prediction. |
