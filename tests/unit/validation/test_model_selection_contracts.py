from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from vacoda.steps.validation import model_selection


def _cfg(tmp_path: Path) -> SimpleNamespace:
    enabled_models = {
        "embedding_primary": SimpleNamespace(type="embedding_mlp"),
        "ridge_fallback": SimpleNamespace(type="ridge"),
    }

    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401"),
        engine=SimpleNamespace(threads=2),
        model=SimpleNamespace(
            target=SimpleNamespace(column="quantity_reconciled_kg", transform="log"),
            models=SimpleNamespace(enabled=lambda: enabled_models),
        ),
        product_path=lambda product: tmp_path / "products" / "target_selected_model.parquet",
    )


def _predictions_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "held_out_year": 2024,
                "model_name": "embedding_primary",
                "model_type": "embedding_mlp",
                "target_transformed": 10.0,
                "prediction_transformed": 10.1,
            },
            {
                "year": 2024,
                "exporter_iso": "USA",
                "importer_iso": "DEU",
                "target_cmd": "440112",
                "held_out_year": 2024,
                "model_name": "embedding_primary",
                "model_type": "embedding_mlp",
                "target_transformed": 20.0,
                "prediction_transformed": 19.9,
            },
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "held_out_year": 2024,
                "model_name": "ridge_fallback",
                "model_type": "ridge",
                "target_transformed": 10.0,
                "prediction_transformed": 12.0,
            },
            {
                "year": 2024,
                "exporter_iso": "USA",
                "importer_iso": "DEU",
                "target_cmd": "440112",
                "held_out_year": 2024,
                "model_name": "ridge_fallback",
                "model_type": "ridge",
                "target_transformed": 20.0,
                "prediction_transformed": 18.0,
            },
        ]
    )


def test_select_validation_model_reuse_returns_expected_contract_and_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = _cfg(tmp_path)
    model_predictions_path = tmp_path / "model" / "predictions.parquet"
    model_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    model_predictions_path.write_text("x", encoding="utf-8")

    expected_selected = model_predictions_path.parent / cfg.product_path("selected_model").name
    pd.DataFrame(
        [
            {
                "model_name": "ridge_fallback",
                "model_type": "ridge",
                "selection_value": 0.123,
            }
        ]
    ).to_parquet(expected_selected, index=False)

    monkeypatch.setattr(
        model_selection,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    result = model_selection.select_validation_model(
        cfg=cfg,
        model_predictions_path=model_predictions_path,
        run_id="run-val-select-1",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["reused"] is True
    assert result["selected_model_path"] == expected_selected
    assert result["selected_model_name"] == "ridge_fallback"
    assert result["selected_fallback_model_path"] is None


def test_select_validation_model_rebuild_writes_primary_and_fallback_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = _cfg(tmp_path)
    model_predictions_path = tmp_path / "model" / "predictions.parquet"
    model_predictions_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = _predictions_df()
    predictions.to_parquet(model_predictions_path, index=False)

    monkeypatch.setattr(
        model_selection,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "mismatch"),
    )
    monkeypatch.setattr(model_selection, "write_manifest", lambda **kwargs: None)

    result = model_selection.select_validation_model(
        cfg=cfg,
        model_predictions_path=model_predictions_path,
        run_id="run-val-select-2",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    expected_selected = model_predictions_path.parent / cfg.product_path("selected_model").name
    expected_fallback = expected_selected.with_name(
        expected_selected.name.replace("_selected_model.parquet", "_selected_fallback_model.parquet")
    )

    assert result["status"] == "completed"
    assert result["reused"] is False
    assert result["selected_model_path"] == expected_selected
    assert result["selected_model_name"] == "embedding_primary"
    assert result["selected_model_type"] == "embedding_mlp"
    assert result["selected_fallback_model_path"] == expected_fallback
    assert result["selected_fallback_model_name"] == "ridge_fallback"
    assert expected_selected.is_file()
    assert expected_fallback.is_file()


def test_select_validation_model_rebuilds_when_primary_reusable_but_fallback_not_reusable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = _cfg(tmp_path)
    model_predictions_path = tmp_path / "model" / "predictions.parquet"
    model_predictions_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = _predictions_df()
    predictions.to_parquet(model_predictions_path, index=False)

    expected_selected = model_predictions_path.parent / cfg.product_path("selected_model").name
    pd.DataFrame(
        [
            {
                "model_name": "embedding_primary",
                "model_type": "embedding_mlp",
                "selection_value": 0.1,
            }
        ]
    ).to_parquet(expected_selected, index=False)

    def validate_manifest_stub(artifact_path, manifest_path, expected_payload):
        if "fallback" in str(artifact_path):
            return (False, "fallback-missing")
        return (True, "primary-ok")

    monkeypatch.setattr(model_selection, "validate_manifest", validate_manifest_stub)
    monkeypatch.setattr(model_selection, "write_manifest", lambda **kwargs: None)

    result = model_selection.select_validation_model(
        cfg=cfg,
        model_predictions_path=model_predictions_path,
        run_id="run-val-select-3",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    expected_fallback = expected_selected.with_name(
        expected_selected.name.replace("_selected_model.parquet", "_selected_fallback_model.parquet")
    )

    assert result["reused"] is False
    assert result["selected_model_path"] == expected_selected
    assert result["selected_fallback_model_path"] == expected_fallback
    assert expected_fallback.is_file()


def test_select_validation_model_uses_explicit_output_path_for_primary_and_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = _cfg(tmp_path)
    model_predictions_path = tmp_path / "model" / "predictions.parquet"
    model_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    _predictions_df().to_parquet(model_predictions_path, index=False)

    explicit_output = tmp_path / "custom" / "validation_selected_model.parquet"
    expected_fallback = explicit_output.with_name("validation_selected_fallback_model.parquet")

    monkeypatch.setattr(
        model_selection,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "mismatch"),
    )
    monkeypatch.setattr(model_selection, "write_manifest", lambda **kwargs: None)

    result = model_selection.select_validation_model(
        cfg=cfg,
        model_predictions_path=model_predictions_path,
        output_path=explicit_output,
        run_id="run-val-select-4",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["reused"] is False
    assert result["selected_model_path"] == explicit_output
    assert result["selected_fallback_model_path"] == expected_fallback
    assert explicit_output.is_file()
    assert expected_fallback.is_file()


def test_select_validation_model_rejects_output_path_without_selected_suffix(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    model_predictions_path = tmp_path / "model" / "predictions.parquet"
    model_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    _predictions_df().to_parquet(model_predictions_path, index=False)

    with pytest.raises(ValueError, match="must end with '_selected_model.parquet'"):
        model_selection.select_validation_model(
            cfg=cfg,
            model_predictions_path=model_predictions_path,
            output_path=tmp_path / "custom" / "validation_model.parquet",
            run_id="run-val-select-5",
            force=False,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )