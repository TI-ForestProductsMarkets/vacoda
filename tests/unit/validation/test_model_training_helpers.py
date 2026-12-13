from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from vacoda.steps.validation import model_training


def test_ordered_unique_preserves_first_occurrence_order() -> None:
    values = ["a", "b", "a", "c", "b"]
    assert model_training._ordered_unique(values) == ["a", "b", "c"]


def test_format_checkpoint_value_handles_int_and_float() -> None:
    assert model_training._format_checkpoint_value(5) == "5"
    assert model_training._format_checkpoint_value(0.125) == "0p125"
    assert model_training._format_checkpoint_value(-2.5) == "m2p5"


def test_validate_model_row_keys_raises_on_missing_keys() -> None:
    frame = pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": None,
                "target_cmd": "440112",
            }
        ]
    )

    with pytest.raises(RuntimeError, match="missing canonical row-key values"):
        model_training._validate_model_row_keys(frame)


def test_validate_model_row_keys_raises_on_duplicates() -> None:
    frame = pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
            },
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
            },
        ]
    )

    with pytest.raises(RuntimeError, match="not unique at canonical model-row grain"):
        model_training._validate_model_row_keys(frame)


def test_model_data_fingerprint_is_order_invariant() -> None:
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            target=SimpleNamespace(column="quantity_reconciled_kg"),
            features=SimpleNamespace(feature_columns=["trade_value_reconciled_constant_usd", "year"]),
        )
    )

    frame_1 = pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "quantity_reconciled_kg": 10.0,
                "trade_value_reconciled_constant_usd": 100.0,
            },
            {
                "year": 2023,
                "exporter_iso": "USA",
                "importer_iso": "DEU",
                "target_cmd": "440112",
                "quantity_reconciled_kg": 8.0,
                "trade_value_reconciled_constant_usd": 80.0,
            },
        ]
    )

    frame_2 = frame_1.iloc[::-1].reset_index(drop=True)

    fp1 = model_training._model_data_fingerprint(frame=frame_1, cfg=cfg)
    fp2 = model_training._model_data_fingerprint(frame=frame_2, cfg=cfg)

    assert fp1 == fp2


def test_model_data_fingerprint_raises_when_column_missing() -> None:
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            target=SimpleNamespace(column="quantity_reconciled_kg"),
            features=SimpleNamespace(feature_columns=["trade_value_reconciled_constant_usd"]),
        )
    )

    frame = pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "quantity_reconciled_kg": 10.0,
            }
        ]
    )

    with pytest.raises(RuntimeError, match=r"missing column\(s\)"):
        model_training._model_data_fingerprint(frame=frame, cfg=cfg)


def _checkpoint_prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "held_out_year": 2024,
                "n_training_rows": 10,
                "n_validation_rows": 2,
                "target_transformed": 1.0,
                "prediction_transformed": 1.1,
                "target_quantity_kg": 2.0,
                "prediction_quantity_kg": 2.2,
            }
        ]
    )


def test_checkpoint_prediction_columns_valid_accepts_required_schema(tmp_path: Path) -> None:
    prediction_path = tmp_path / "predictions.parquet"
    _checkpoint_prediction_frame().to_parquet(prediction_path, index=False)

    reusable, reason = model_training._checkpoint_prediction_columns_valid(
        prediction_path=prediction_path,
    )

    assert reusable is True
    assert "structure is compatible" in reason


def test_checkpoint_prediction_columns_valid_rejects_missing_required_columns(tmp_path: Path) -> None:
    prediction_path = tmp_path / "predictions_missing.parquet"
    frame = _checkpoint_prediction_frame().drop(columns=["prediction_quantity_kg"])
    frame.to_parquet(prediction_path, index=False)

    reusable, reason = model_training._checkpoint_prediction_columns_valid(
        prediction_path=prediction_path,
    )

    assert reusable is False
    assert "missing column" in reason


def test_model_checkpoint_reusable_returns_manifest_reason_when_manifest_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model_training,
        "_model_checkpoint_paths",
        lambda cfg, model_name: {
            "predictions": Path("/tmp/unused_predictions.parquet"),
            "manifest": Path("/tmp/unused_manifest.json"),
        },
    )
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "semantic fingerprint changed"),
    )

    reusable, reason = model_training._model_checkpoint_reusable(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        semantic_payload={"artifact": "validation_model_cross_validation"},
    )

    assert reusable is False
    assert reason == "semantic fingerprint changed"


def test_model_checkpoint_reusable_returns_structure_reason_when_schema_invalid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prediction_path = tmp_path / "bad_predictions.parquet"
    frame = _checkpoint_prediction_frame().drop(columns=["target_quantity_kg"])
    frame.to_parquet(prediction_path, index=False)

    monkeypatch.setattr(
        model_training,
        "_model_checkpoint_paths",
        lambda cfg, model_name: {
            "predictions": prediction_path,
            "manifest": tmp_path / "unused_manifest.json",
        },
    )
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    reusable, reason = model_training._model_checkpoint_reusable(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        semantic_payload={"artifact": "validation_model_cross_validation"},
    )

    assert reusable is False
    assert "missing column" in reason


def test_model_checkpoint_reusable_returns_true_when_manifest_and_schema_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prediction_path = tmp_path / "good_predictions.parquet"
    _checkpoint_prediction_frame().to_parquet(prediction_path, index=False)

    monkeypatch.setattr(
        model_training,
        "_model_checkpoint_paths",
        lambda cfg, model_name: {
            "predictions": prediction_path,
            "manifest": tmp_path / "unused_manifest.json",
        },
    )
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    reusable, reason = model_training._model_checkpoint_reusable(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        semantic_payload={"artifact": "validation_model_cross_validation"},
    )

    assert reusable is True
    assert "structure match" in reason


def test_model_fold_checkpoint_reusable_returns_manifest_reason_when_manifest_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model_training,
        "_model_fold_checkpoint_paths",
        lambda cfg, model_name, held_out_year: {
            "predictions": Path("/tmp/unused_fold_predictions.parquet"),
            "manifest": Path("/tmp/unused_fold_manifest.json"),
        },
    )
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "semantic fingerprint changed"),
    )

    reusable, reason = model_training._model_fold_checkpoint_reusable(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        held_out_year=2024,
        semantic_payload={"artifact": "validation_model_cross_validation_fold"},
    )

    assert reusable is False
    assert reason == "semantic fingerprint changed"


def test_model_fold_checkpoint_reusable_returns_structure_reason_when_schema_invalid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prediction_path = tmp_path / "bad_fold_predictions.parquet"
    frame = _checkpoint_prediction_frame().drop(columns=["prediction_transformed"])
    frame.to_parquet(prediction_path, index=False)

    monkeypatch.setattr(
        model_training,
        "_model_fold_checkpoint_paths",
        lambda cfg, model_name, held_out_year: {
            "predictions": prediction_path,
            "manifest": tmp_path / "unused_fold_manifest.json",
        },
    )
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    reusable, reason = model_training._model_fold_checkpoint_reusable(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        held_out_year=2024,
        semantic_payload={"artifact": "validation_model_cross_validation_fold"},
    )

    assert reusable is False
    assert "missing column" in reason


def test_model_fold_checkpoint_reusable_returns_true_when_manifest_and_schema_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prediction_path = tmp_path / "good_fold_predictions.parquet"
    _checkpoint_prediction_frame().to_parquet(prediction_path, index=False)

    monkeypatch.setattr(
        model_training,
        "_model_fold_checkpoint_paths",
        lambda cfg, model_name, held_out_year: {
            "predictions": prediction_path,
            "manifest": tmp_path / "unused_fold_manifest.json",
        },
    )
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    reusable, reason = model_training._model_fold_checkpoint_reusable(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        held_out_year=2024,
        semantic_payload={"artifact": "validation_model_cross_validation_fold"},
    )

    assert reusable is True
    assert "structure match" in reason


def test_model_run_dir_includes_sorted_embedding_losses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(model_training, "training_definition_name", lambda cfg: "traindef")

    cfg = SimpleNamespace(
        product_path=lambda product: tmp_path / "products" / "model_predictions.parquet",
        model=SimpleNamespace(
            models=SimpleNamespace(
                enabled=lambda: {
                    "ridge_primary": SimpleNamespace(type="ridge", parameters={"alpha": 1.0}),
                    "emb_a": SimpleNamespace(type="embedding_mlp", parameters={"loss": "MAE"}),
                    "emb_b": SimpleNamespace(type="embedding_mlp", parameters={"loss": "mse"}),
                }
            )
        ),
    )

    run_dir = model_training._model_run_dir(cfg=cfg)

    assert run_dir == tmp_path / "products" / "traindef__loss_mae_mse"


def test_model_checkpoint_dir_suffix_applies_only_to_embedding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(model_training, "training_definition_name", lambda cfg: "traindef")

    cfg = SimpleNamespace(
        output_dir=lambda: tmp_path / "output",
        model=SimpleNamespace(
            models=SimpleNamespace(
                enabled=lambda: {
                    "ridge_primary": SimpleNamespace(type="ridge", parameters={"alpha": 1.0}),
                    "emb_primary": SimpleNamespace(type="embedding_mlp", parameters={"loss": "mae"}),
                }
            )
        ),
    )

    ridge_dir = model_training._model_checkpoint_dir(cfg=cfg, model_name="ridge_primary")
    emb_dir = model_training._model_checkpoint_dir(cfg=cfg, model_name="emb_primary")

    assert ridge_dir == tmp_path / "output" / "model" / "traindef" / "checkpoints" / "models" / "ridge_primary"
    assert emb_dir == tmp_path / "output" / "model" / "traindef" / "checkpoints" / "models" / "emb_primary__loss_mae"


def test_model_fold_checkpoint_paths_use_predictions_and_manifest_consistently(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        model_training,
        "_model_checkpoint_dir",
        lambda cfg, model_name: tmp_path / "checkpoints" / model_name,
    )

    paths = model_training._model_fold_checkpoint_paths(
        cfg=SimpleNamespace(),
        model_name="ridge_primary",
        held_out_year=2024,
    )

    expected_predictions = tmp_path / "checkpoints" / "ridge_primary" / "folds" / "2024" / "predictions.parquet"
    assert paths["predictions"] == expected_predictions
    assert paths["manifest"] == model_training.manifest_path_for(expected_predictions)


def test_combined_predictions_manifest_path_matches_manifest_for_output(tmp_path: Path) -> None:
    output_path = tmp_path / "products" / "model_predictions.parquet"

    manifest_path = model_training._combined_predictions_manifest_path(output_path=output_path)

    assert manifest_path == model_training.manifest_path_for(output_path)


def _training_input_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "year": 2023,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "trade_value_reconciled_constant_usd": 100.0,
                "quantity_reconciled_kg": 10.0,
                "training_selected": True,
                "cif_fob_unresolved": False,
            },
            {
                "year": 2024,
                "exporter_iso": "USA",
                "importer_iso": "DEU",
                "target_cmd": "440112",
                "trade_value_reconciled_constant_usd": 110.0,
                "quantity_reconciled_kg": 11.0,
                "training_selected": True,
                "cif_fob_unresolved": False,
            },
        ]
    )


def _training_cfg(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401"),
        engine=SimpleNamespace(threads=1),
        output_dir=lambda: tmp_path / "output",
        product_path=lambda product: tmp_path / "products" / {
            "model_predictions": "model_predictions.parquet",
        }[product],
        model=SimpleNamespace(
            target=SimpleNamespace(column="quantity_reconciled_kg", transform="log"),
            validation=SimpleNamespace(year_column="year", minimum_training_years=1, strategy="expanding_window"),
            features=SimpleNamespace(
                numeric={"trade_value_reconciled_constant_usd": SimpleNamespace(transform="none")},
                categorical=["exporter_iso", "importer_iso", "target_cmd"],
                feature_columns=["trade_value_reconciled_constant_usd", "exporter_iso", "importer_iso", "target_cmd"],
            ),
            models=SimpleNamespace(
                enabled=lambda: {
                    "ridge_primary": SimpleNamespace(type="ridge", parameters={"alpha": 1.0}),
                }
            ),
            random_seed=7,
        ),
    )


def test_train_validation_models_return_contract_when_all_model_checkpoints_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _training_cfg(tmp_path)
    input_path = tmp_path / "input.parquet"
    _training_input_frame().to_parquet(input_path, index=False)

    output_path = tmp_path / "run" / "model_predictions.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_path = tmp_path / "checkpoints" / "ridge_primary" / "predictions.parquet"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    _checkpoint_prediction_frame().to_parquet(checkpoint_path, index=False)

    _checkpoint_prediction_frame().to_parquet(output_path, index=False)

    monkeypatch.setattr(model_training, "_model_run_dir", lambda cfg: tmp_path / "run")
    monkeypatch.setattr(model_training, "_model_checkpoint_reusable", lambda cfg, model_name, semantic_payload: (True, "matched"))
    monkeypatch.setattr(
        model_training,
        "_model_checkpoint_paths",
        lambda cfg, model_name: {
            "predictions": checkpoint_path,
            "manifest": tmp_path / "checkpoints" / "ridge_primary" / "predictions.manifest.json",
        },
    )
    monkeypatch.setattr(model_training, "_model_semantic_payload", lambda **kwargs: {"artifact": "validation_model_cross_validation"})
    monkeypatch.setattr(model_training, "_combined_predictions_semantic_payload", lambda **kwargs: {"artifact": "validation_model_predictions_combined"})
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    result = model_training.train_validation_models(
        cfg=cfg,
        input_path=input_path,
        run_id="run-model-training-reuse",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["output_path"] == output_path
    assert result["model_predictions_path"] == output_path
    assert result["n_models"] == 1
    assert result["n_validation_years"] == 1
    assert result["n_prediction_rows"] == 1
    assert result["n_reused_models"] == 1
    assert result["n_rebuilt_models"] == 0
    assert result["reused"] is True


def test_train_validation_models_return_contract_when_model_rebuilt_from_fold_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _training_cfg(tmp_path)
    input_path = tmp_path / "input.parquet"
    _training_input_frame().to_parquet(input_path, index=False)

    output_path = tmp_path / "run" / "model_predictions.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fold_checkpoint_path = (
        tmp_path / "folds" / "ridge_primary" / "2024" / "predictions.parquet"
    )
    fold_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    _checkpoint_prediction_frame().to_parquet(fold_checkpoint_path, index=False)

    model_checkpoint_path = tmp_path / "checkpoints" / "ridge_primary" / "predictions.parquet"
    model_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(model_training, "_model_run_dir", lambda cfg: tmp_path / "run")
    monkeypatch.setattr(model_training, "_model_checkpoint_reusable", lambda cfg, model_name, semantic_payload: (False, "missing"))
    monkeypatch.setattr(
        model_training,
        "_model_checkpoint_paths",
        lambda cfg, model_name: {
            "predictions": model_checkpoint_path,
            "manifest": tmp_path / "checkpoints" / "ridge_primary" / "predictions.manifest.json",
        },
    )
    monkeypatch.setattr(model_training, "_model_fold_checkpoint_reusable", lambda cfg, model_name, held_out_year, semantic_payload: (True, "matched"))
    monkeypatch.setattr(
        model_training,
        "_model_fold_checkpoint_paths",
        lambda cfg, model_name, held_out_year: {
            "predictions": fold_checkpoint_path,
            "manifest": tmp_path / "folds" / "ridge_primary" / "2024" / "predictions.manifest.json",
        },
    )
    monkeypatch.setattr(model_training, "_model_semantic_payload", lambda **kwargs: {"artifact": "validation_model_cross_validation"})
    monkeypatch.setattr(model_training, "_model_fold_semantic_payload", lambda **kwargs: {"artifact": "validation_model_cross_validation_fold"})
    monkeypatch.setattr(model_training, "_combined_predictions_semantic_payload", lambda **kwargs: {"artifact": "validation_model_predictions_combined"})

    def write_model_checkpoint_stub(*, cfg, model_name, predictions, semantic_payload):
        predictions.to_parquet(model_checkpoint_path, index=False)
        return model_checkpoint_path

    monkeypatch.setattr(model_training, "_write_model_checkpoint", write_model_checkpoint_stub)

    writes = {"count": 0}

    def write_manifest_stub(**kwargs):
        writes["count"] += 1

    monkeypatch.setattr(model_training, "write_manifest", write_manifest_stub)
    monkeypatch.setattr(
        model_training,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "combined-missing"),
    )

    result = model_training.train_validation_models(
        cfg=cfg,
        input_path=input_path,
        run_id="run-model-training-rebuild",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["output_path"] == output_path
    assert result["model_predictions_path"] == output_path
    assert result["n_models"] == 1
    assert result["n_validation_years"] == 1
    assert result["n_prediction_rows"] == 1
    assert result["n_reused_models"] == 0
    assert result["n_rebuilt_models"] == 1
    assert result["reused"] is False
    assert writes["count"] == 1