from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import TargetEncoder

from vacoda.steps.validation import inference


def _logger() -> SimpleNamespace:
    return SimpleNamespace(info=lambda *args, **kwargs: None)


def _cfg(*, numeric_transform: str = "log") -> SimpleNamespace:
    return SimpleNamespace(
        engine=SimpleNamespace(threads=1),
        model=SimpleNamespace(
            features=SimpleNamespace(
                numeric={
                    "trade_value_reconciled_constant_usd": SimpleNamespace(transform=numeric_transform),
                },
                categorical=["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
            ),
            target=SimpleNamespace(column="quantity_reconciled_kg", transform="log"),
        ),
    )


def test_validate_bundle_identity_accepts_matching_metadata() -> None:
    inference._validate_bundle_identity(
        bundle={"model_name": "ridge_primary", "model_type": "ridge"},
        metadata={"model_name": "ridge_primary", "model_type": "ridge"},
    )


def test_validate_bundle_identity_rejects_name_mismatch() -> None:
    with pytest.raises(RuntimeError, match="model name does not match"):
        inference._validate_bundle_identity(
            bundle={"model_name": "other", "model_type": "ridge"},
            metadata={"model_name": "ridge_primary", "model_type": "ridge"},
        )


def test_validate_bundle_identity_rejects_type_mismatch() -> None:
    with pytest.raises(RuntimeError, match="model type does not match"):
        inference._validate_bundle_identity(
            bundle={"model_name": "ridge_primary", "model_type": "mlp"},
            metadata={"model_name": "ridge_primary", "model_type": "ridge"},
        )


def test_validate_bundle_feature_contract_accepts_embedding_match() -> None:
    cfg = _cfg()
    bundle = {
        "preprocessing": {
            "numeric_columns": ["trade_value_reconciled_constant_usd"],
            "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
        }
    }

    inference._validate_bundle_feature_contract(
        bundle=bundle,
        cfg=cfg,
        model_type="embedding_mlp",
    )


def test_validate_bundle_feature_contract_rejects_numeric_mismatch() -> None:
    cfg = _cfg()
    bundle = {
        "preprocessing": {
            "numeric_columns": ["other_numeric_feature"],
            "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
        }
    }

    with pytest.raises(RuntimeError, match="numeric Validation features do not match"):
        inference._validate_bundle_feature_contract(
            bundle=bundle,
            cfg=cfg,
            model_type="embedding_mlp",
        )


def test_validate_bundle_feature_contract_rejects_missing_embedding_preprocessing() -> None:
    with pytest.raises(RuntimeError, match="missing preprocessing state"):
        inference._validate_bundle_feature_contract(
            bundle={},
            cfg=_cfg(),
            model_type="embedding_mlp",
        )


def test_model_input_valid_mask_rejects_missing_zero_negative_and_infinite_log_values() -> None:
    cfg = _cfg(numeric_transform="log")
    frame = pd.DataFrame(
        {
            "trade_value_reconciled_constant_usd": [
                10.0,
                0.0,
                -1.0,
                np.inf,
                np.nan,
            ]
        }
    )

    valid = inference._model_input_valid_mask(frame=frame, cfg=cfg)

    assert valid.tolist() == [True, False, False, False, False]


def test_model_input_valid_mask_accepts_finite_none_values() -> None:
    cfg = _cfg(numeric_transform="none")
    frame = pd.DataFrame(
        {"trade_value_reconciled_constant_usd": [-10.0, 0.0, 10.0]}
    )

    valid = inference._model_input_valid_mask(frame=frame, cfg=cfg)

    assert valid.all()


def test_model_input_valid_mask_rejects_unsupported_transform() -> None:
    cfg = _cfg(numeric_transform="square")

    with pytest.raises(RuntimeError, match="Unsupported numeric feature transform"):
        inference._model_input_valid_mask(
            frame=pd.DataFrame({"trade_value_reconciled_constant_usd": [1.0]}),
            cfg=cfg,
        )


def test_support_flags_from_mappings_marks_seen_and_unseen_categories() -> None:
    frame = pd.DataFrame(
        {
            "exporter_iso": ["DEU", "ZZZ", None],
            "importer_iso": ["NLD", "NLD", "NLD"],
            "target_cmd": ["440112", "440112", "440999"],
            "target_hs4": ["4401", "4401", "4409"],
        }
    )

    mappings = {
        "exporter_iso": {"DEU": 1, "NLD": 2},
        "importer_iso": {"NLD": 1},
        "target_cmd": {"440112": 1},
        "target_hs4": {"4401": 1},
    }

    flags = inference._support_flags_from_mappings(
        feature_frame=frame,
        categorical_columns=list(mappings.keys()),
        categorical_mappings=mappings,
    )

    assert flags["exporter_seen"].tolist() == [True, False, False]
    assert flags["importer_seen"].tolist() == [True, True, True]
    assert flags["hs6_seen"].tolist() == [True, True, False]
    assert flags["hs4_seen"].tolist() == [True, True, False]


def test_support_flags_rejects_missing_mapping() -> None:
    frame = pd.DataFrame({"exporter_iso": ["DEU"]})

    with pytest.raises(RuntimeError, match="missing feature"):
        inference._support_flags_from_mappings(
            feature_frame=frame,
            categorical_columns=["exporter_iso"],
            categorical_mappings={},
        )


def test_sklearn_support_flags_marks_target_encoder_categories() -> None:
    training_frame = pd.DataFrame(
        {
            "exporter_iso": ["DEU", "NLD"],
            "importer_iso": ["NLD", "DEU"],
        }
    )

    encoder = TargetEncoder(target_type="continuous", cv=2, random_state=7)
    encoder.fit(
        training_frame[["exporter_iso", "importer_iso"]],
        np.array([1.0, 2.0]),
    )

    probe_frame = pd.DataFrame(
        {
            "exporter_iso": ["DEU", "ZZZ"],
            "importer_iso": ["NLD", "DEU"],
        }
    )

    bundle = {
        "categorical_columns": ["exporter_iso", "importer_iso"],
        "target_encoder": encoder,
    }

    flags = inference._sklearn_support_flags(feature_frame=probe_frame, bundle=bundle)

    assert "exporter_seen" in flags
    assert "importer_seen" in flags
    assert flags["exporter_seen"].tolist() == [True, False]


def test_sklearn_support_flags_rejects_missing_target_encoder() -> None:
    frame = pd.DataFrame({"exporter_iso": ["DEU"]})

    with pytest.raises(RuntimeError, match="no TargetEncoder state"):
        inference._sklearn_support_flags(
            feature_frame=frame,
            bundle={"categorical_columns": ["exporter_iso"]},
        )


def test_inverse_target_transform_log_exp_and_none() -> None:
    log_result = inference._inverse_target_transform(
        prediction=np.array([0.0, np.log(10.0)]),
        target_transform="log",
    )
    none_result = inference._inverse_target_transform(
        prediction=np.array([1.0, 10.0]),
        target_transform="none",
    )

    assert np.allclose(log_result, np.array([1.0, 10.0]), atol=1e-8)
    assert np.array_equal(none_result, np.array([1.0, 10.0]))


def test_inverse_target_transform_rejects_overflow_and_unsupported_transform() -> None:
    with pytest.raises(RuntimeError, match="non-positive or non-finite"):
        inference._inverse_target_transform(
            prediction=np.array([1000.0]),
            target_transform="log",
        )

    with pytest.raises(RuntimeError, match="Unsupported fitted target transform"):
        inference._inverse_target_transform(
            prediction=np.array([1.0]),
            target_transform="square",
        )


def test_predict_sklearn_model_reproduces_ridge_predictions_and_support_flags() -> None:
    frame = pd.DataFrame(
        {
            "trade_value_reconciled_constant_usd": [10.0, 20.0, 30.0],
            "exporter_iso": ["DEU", "USA", "DEU"],
        }
    )

    encoder = TargetEncoder(target_type="continuous", cv=2, random_state=7)
    encoded = encoder.fit_transform(
        frame[["exporter_iso"]],
        np.array([1.0, 2.0, 3.0]),
    )

    x_encoded = np.column_stack(
        [frame[["trade_value_reconciled_constant_usd"]].to_numpy(dtype=float), encoded]
    )
    estimator = Ridge(alpha=1.0)
    estimator.fit(x_encoded, np.array([1.0, 2.0, 3.0]))

    bundle = {
        "estimator": estimator,
        "target_encoder": encoder,
        "numeric_columns": ["trade_value_reconciled_constant_usd"],
        "categorical_columns": ["exporter_iso"],
    }

    prediction, flags = inference._predict_sklearn_model(feature_frame=frame, bundle=bundle)

    assert len(prediction) == len(frame)
    assert np.isfinite(prediction).all()
    assert flags["exporter_seen"].tolist() == [True, True, True]


def test_predict_sklearn_model_rejects_missing_estimator() -> None:
    with pytest.raises(RuntimeError, match="missing estimator"):
        inference._predict_sklearn_model(
            feature_frame=pd.DataFrame({"value": [1.0]}),
            bundle={"numeric_columns": ["value"]},
        )


def test_predict_sklearn_model_rejects_missing_target_encoder() -> None:
    frame = pd.DataFrame({"exporter_iso": ["DEU"]})

    with pytest.raises(RuntimeError, match="missing TargetEncoder state"):
        inference._predict_sklearn_model(
            feature_frame=frame,
            bundle={
                "estimator": Ridge(alpha=1.0),
                "numeric_columns": [],
                "categorical_columns": ["exporter_iso"],
            },
        )


def test_build_residual_evidence_handles_valid_missing_zero_and_invalid_prediction_rows() -> None:
    evidence = inference._build_residual_evidence(
        observed_quantity=pd.Series([10.0, 0.0, np.nan, 100.0, np.inf]),
        prediction_log_quantity=np.array([np.log(10.0), np.log(1.0), np.log(1.0), np.inf, np.log(100.0)]),
    )

    assert bool(evidence.loc[0, "model_prediction_available"])
    assert bool(evidence.loc[0, "observed_quantity_valid_for_log"])
    assert evidence.loc[0, "quantity_log_residual"] == pytest.approx(0.0)

    assert not bool(evidence.loc[1, "observed_quantity_valid_for_log"])
    assert not bool(evidence.loc[2, "observed_quantity_available"])
    assert not bool(evidence.loc[3, "model_prediction_available"])
    assert not bool(evidence.loc[4, "observed_quantity_valid_for_log"])


def test_build_residual_evidence_keeps_residual_nan_when_observation_invalid() -> None:
    evidence = inference._build_residual_evidence(
        observed_quantity=pd.Series(["not-a-number", 4.0]),
        prediction_log_quantity=np.array([np.log(2.0), np.log(4.0)]),
    )

    assert not bool(evidence.loc[0, "observed_quantity_available"])
    assert not bool(evidence.loc[0, "observed_quantity_valid_for_log"])
    assert np.isnan(evidence.loc[0, "quantity_log_residual"])
    assert evidence.loc[1, "quantity_log_residual"] == pytest.approx(0.0)


def test_read_fitted_model_metadata_returns_contract(tmp_path: Path) -> None:
    import pandas as pd

    metadata_path = tmp_path / "fitted_metadata.parquet"
    pd.DataFrame(
        [{
            "model_name": "ridge_primary",
            "model_type": "ridge",
            "training_rows": 123,
            "final_epochs": 7,
        }]
    ).to_parquet(metadata_path, index=False)

    metadata = inference._read_fitted_model_metadata(fitted_model_path=metadata_path)

    assert metadata == {
        "model_name": "ridge_primary",
        "model_type": "ridge",
        "training_rows": 123,
        "final_epochs": 7,
    }


def test_read_fitted_model_metadata_rejects_empty_artifact(tmp_path: Path) -> None:
    import pandas as pd

    metadata_path = tmp_path / "empty_fitted_metadata.parquet"
    pd.DataFrame(
        columns=["model_name", "model_type", "training_rows", "final_epochs"]
    ).to_parquet(metadata_path, index=False)

    with pytest.raises(RuntimeError, match="metadata is empty"):
        inference._read_fitted_model_metadata(fitted_model_path=metadata_path)


def test_load_bundle_loads_dictionary_payload(tmp_path: Path) -> None:
    import pickle

    bundle_path = tmp_path / "ridge_bundle.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump({"model_name": "ridge_primary", "model_type": "ridge"}, handle)

    bundle = inference._load_bundle(model_bundle_path=bundle_path, model_type="ridge")

    assert bundle["model_name"] == "ridge_primary"
    assert bundle["model_type"] == "ridge"


def test_load_bundle_rejects_non_dictionary_payload(tmp_path: Path) -> None:
    import pickle

    bundle_path = tmp_path / "bad_bundle.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(["not", "a", "dict"], handle)

    with pytest.raises(RuntimeError, match="does not contain a dictionary"):
        inference._load_bundle(model_bundle_path=bundle_path, model_type="ridge")
