from __future__ import annotations

from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import Ridge

from vacoda.steps.validation import model_fitting, model_training


def _logger() -> SimpleNamespace:
    return SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
    )


def _embedding_parameters(
    *,
    max_epochs: int = 4,
    early_stopping: bool = True,
    patience: int = 2,
    min_delta: float = 0.0,
) -> dict[str, float | int | bool | str]:
    return {
        "loss": "mse",
        "batch_size": 2,
        "learning_rate": 0.01,
        "max_epochs": max_epochs,
        "patience": patience,
        "early_stopping": early_stopping,
        "min_delta": min_delta,
        "internal_validation_fraction": 0.4,
        "exporter_embedding_dim": 2,
        "importer_embedding_dim": 2,
        "product_embedding_dim": 2,
        "hs4_embedding_dim": 2,
        "hidden_layer_1": 8,
        "hidden_layer_2": 4,
    }


def _make_cfg(
    tmp_path: Path,
    *,
    target_column: str,
    seed: int = 7,
    selected_model_name: str = "embedding_primary",
    selected_model_type: str = "embedding_mlp",
    parameters: dict[str, float | int | bool | str] | None = None,
) -> SimpleNamespace:
    params = parameters or _embedding_parameters()

    enabled_models = {
        selected_model_name: SimpleNamespace(
            type=selected_model_type,
            parameters=params,
        )
    }

    products = {
        "selected_model": tmp_path / "products" / "target_selected_model.parquet",
        "value_selected_model": tmp_path / "products" / "value_selected_model.parquet",
        "fitted_model": tmp_path / "products" / "target_fitted_model.parquet",
        "value_fitted_model": tmp_path / "products" / "value_fitted_model.parquet",
    }

    feature_numeric = {
        "trade_value_reconciled_constant_usd": SimpleNamespace(transform="log")
    }
    feature_categorical = [
        "exporter_iso",
        "importer_iso",
        "target_cmd",
        "target_hs4",
    ]

    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401"),
        engine=SimpleNamespace(threads=1),
        output_dir=lambda: tmp_path / "output",
        product_path=lambda product: products[product],
        model=SimpleNamespace(
            target=SimpleNamespace(column=target_column, transform="log"),
            validation=SimpleNamespace(year_column="year"),
            features=SimpleNamespace(
                numeric=feature_numeric,
                categorical=feature_categorical,
                feature_columns=[*feature_numeric.keys(), *feature_categorical],
            ),
            models=SimpleNamespace(enabled=lambda: enabled_models),
            random_seed=seed,
        ),
        value_model=None,
    )


def _training_frame() -> pd.DataFrame:
    rows = []
    exporters = ["DEU", "USA", "BRA", "SWE", "NOR", "FRA", "NLD", "CAN"]
    importers = ["NLD", "DEU", "USA", "ITA", "ESP", "DNK", "BEL", "MEX"]
    for i in range(8):
        rows.append(
            {
                "year": 2020 + (i % 3),
                "exporter_iso": exporters[i],
                "importer_iso": importers[i],
                "target_cmd": f"44{i:04d}",
                "target_hs4": "4401",
                "trade_value_reconciled_constant_usd": float(100 + (20 * i)),
                "quantity_reconciled_kg": float(50 + (5 * i)),
                "value_reconciled_constant_usd": float(200 + (25 * i)),
                "training_selected": i % 3 != 0,
            }
        )
    return pd.DataFrame(rows)


def _write_selected_model(path: Path, model_name: str, model_type: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "model_name": model_name,
                "model_type": model_type,
                "selection_metric": "mae_log",
                "selection_direction": "minimize",
                "selection_value": 0.123,
            }
        ]
    ).to_parquet(path, index=False)


def _embedding_arrays(cfg: SimpleNamespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    frame = _training_frame()
    selected = frame.loc[frame["training_selected"]].reset_index(drop=True)

    x = model_training._build_feature_frame(frame=selected, cfg=cfg)
    y = model_training._build_target(frame=selected, cfg=cfg)

    preprocessing = model_fitting._fit_embedding_preprocessor(frame=x, cfg=cfg)
    x_numeric, x_categorical = model_fitting._transform_embedding_features(
        frame=x,
        preprocessing=preprocessing,
    )
    return x_numeric, x_categorical, y, preprocessing


def test_phase_a_history_records_training_and_internal_validation_loss() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    params = _embedding_parameters(max_epochs=3, early_stopping=False)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    history_rows: list[dict[str, object]] = []

    best_epoch, best_loss, _ = model_fitting._determine_embedding_best_epoch(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=history_rows,
        fitting_indices=np.array([0, 1, 2]),
        validation_indices=np.array([3, 4]),
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        cfg=cfg,
        logger=_logger(),
    )

    assert 1 <= best_epoch <= 3
    assert np.isfinite(best_loss)
    assert len(history_rows) == 3
    assert all(row["phase"] == "epoch_selection" for row in history_rows)
    assert all(row["internal_validation_loss"] is not None for row in history_rows)
    assert all(np.isfinite(float(row["train_loss"])) for row in history_rows)


def test_phase_b_history_records_train_loss_with_internal_validation_none() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    params = _embedding_parameters(max_epochs=3)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    history_rows: list[dict[str, object]] = []

    model, _ = model_fitting._fit_embedding_full_population(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=history_rows,
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        final_epochs=2,
        cfg=cfg,
        logger=_logger(),
    )

    assert isinstance(model, model_training.EmbeddingMLP)
    assert len(history_rows) == 2
    assert all(row["phase"] == "final_fit" for row in history_rows)
    assert all(row["internal_validation_loss"] is None for row in history_rows)


def test_epoch_selection_respects_patience_and_min_delta() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    params = _embedding_parameters(max_epochs=8, early_stopping=True, patience=1, min_delta=1e6)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    history_rows: list[dict[str, object]] = []

    best_epoch, _, _ = model_fitting._determine_embedding_best_epoch(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=history_rows,
        fitting_indices=np.array([0, 1, 2]),
        validation_indices=np.array([3, 4]),
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        cfg=cfg,
        logger=_logger(),
    )

    assert 1 <= best_epoch <= 2
    assert len(history_rows) == 2


def test_one_epoch_embedding_full_fit_completes() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    params = _embedding_parameters(max_epochs=3)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    history_rows: list[dict[str, object]] = []

    model, duration = model_fitting._fit_embedding_full_population(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=history_rows,
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        final_epochs=1,
        cfg=cfg,
        logger=_logger(),
    )

    assert isinstance(model, model_training.EmbeddingMLP)
    assert duration >= 0.0
    assert len(history_rows) == 1


def test_fit_selected_writes_history_parquet_and_quantity_value_paths_distinct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    _training_frame().to_parquet(training_sample_path, index=False)

    cfg_quantity = _make_cfg(tmp_path, target_column="quantity_reconciled_kg")
    cfg_value = _make_cfg(tmp_path, target_column="value_reconciled_constant_usd")

    selected_quantity = cfg_quantity.product_path("selected_model")
    selected_value = cfg_value.product_path("value_selected_model")

    _write_selected_model(selected_quantity, "embedding_primary", "embedding_mlp")
    _write_selected_model(selected_value, "embedding_primary", "embedding_mlp")

    monkeypatch.setattr(model_fitting, "write_manifest", lambda **kwargs: None)
    monkeypatch.setattr(
        model_fitting,
        "_fitted_model_semantic_payload",
        lambda **kwargs: {"artifact": "validation_fitted_model", "cache_version": 2},
    )

    quantity_result = model_fitting.fit_selected_validation_model(
        cfg=cfg_quantity,
        training_sample_path=training_sample_path,
        selected_model_path=selected_quantity,
        run_id="run-fit-history-quantity",
        force=True,
        logger=_logger(),
    )

    value_result = model_fitting.fit_selected_validation_model(
        cfg=cfg_value,
        training_sample_path=training_sample_path,
        selected_model_path=selected_value,
        run_id="run-fit-history-value",
        force=True,
        logger=_logger(),
    )

    quantity_history = quantity_result["fitted_model_path"].with_name("target_training_history.parquet")
    value_history = value_result["fitted_model_path"].with_name("value_training_history.parquet")

    assert quantity_history != value_history
    assert quantity_history.is_file()
    assert value_history.is_file()

    quantity_columns = set(pd.read_parquet(quantity_history).columns)
    value_columns = set(pd.read_parquet(value_history).columns)
    expected_columns = {
        "phase",
        "epoch",
        "train_loss",
        "internal_validation_loss",
        "epoch_seconds",
        "loss_function",
        "model_name",
        "model_type",
        "training_data_sha256",
        "selected_final_epoch",
    }

    assert expected_columns.issubset(quantity_columns)
    assert expected_columns.issubset(value_columns)


def test_training_selected_controls_fitting_population(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _training_frame()
    selected_count = int(frame["training_selected"].sum())

    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(
        tmp_path,
        target_column="quantity_reconciled_kg",
        selected_model_name="ridge_primary",
        selected_model_type="ridge",
        parameters={"alpha": 1.0},
    )
    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "ridge_primary", "ridge")

    monkeypatch.setattr(model_fitting, "write_manifest", lambda **kwargs: None)
    monkeypatch.setattr(
        model_fitting,
        "_fitted_model_semantic_payload",
        lambda **kwargs: {"artifact": "validation_fitted_model", "cache_version": 2},
    )

    observed = {}
    original_build_feature_frame = model_fitting._build_feature_frame
    original_build_target = model_fitting._build_target

    def build_feature_frame_wrapper(*, frame, cfg):
        observed["feature_rows"] = len(frame)
        return original_build_feature_frame(frame=frame, cfg=cfg)

    def build_target_wrapper(*, frame, cfg):
        observed["target_rows"] = len(frame)
        return original_build_target(frame=frame, cfg=cfg)

    monkeypatch.setattr(model_fitting, "_build_feature_frame", build_feature_frame_wrapper)
    monkeypatch.setattr(model_fitting, "_build_target", build_target_wrapper)

    def sklearn_stub(*, x_all, y_all, model_type, parameters, cfg, logger):
        return {
            "estimator": Ridge(alpha=1.0),
            "target_encoder": None,
            "numeric_columns": list(cfg.model.features.numeric.keys()),
            "categorical_columns": list(cfg.model.features.categorical),
            "final_iterations": None,
        }

    monkeypatch.setattr(model_fitting, "_fit_sklearn_production_model", sklearn_stub)

    result = model_fitting.fit_selected_validation_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        run_id="run-fit-population",
        force=True,
        logger=_logger(),
    )

    assert result["training_rows"] == selected_count
    assert observed["feature_rows"] == selected_count
    assert observed["target_rows"] == selected_count


def test_embedding_population_split_is_non_overlapping_deterministic_and_phase_b_uses_all_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    frame = _training_frame()
    frame.to_parquet(training_sample_path, index=False)
    selected_count = int(frame["training_selected"].sum())

    cfg = _make_cfg(tmp_path, target_column="quantity_reconciled_kg", seed=42)
    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "embedding_primary", "embedding_mlp")

    monkeypatch.setattr(model_fitting, "write_manifest", lambda **kwargs: None)
    monkeypatch.setattr(
        model_fitting,
        "_fitted_model_semantic_payload",
        lambda **kwargs: {"artifact": "validation_fitted_model", "cache_version": 2},
    )

    run_captures: list[dict[str, object]] = []

    def determine_stub(
        *,
        x_numeric,
        x_categorical,
        y,
        history_rows,
        fitting_indices,
        validation_indices,
        category_sizes,
        parameters,
        cfg,
        logger,
    ):
        history_rows.append(
            {
                "phase": "epoch_selection",
                "epoch": 1,
                "train_loss": 0.1,
                "internal_validation_loss": 0.2,
                "epoch_seconds": 0.0,
                "loss_function": "mse",
            }
        )
        run_captures.append(
            {
                "fit": np.asarray(fitting_indices).copy(),
                "validation": np.asarray(validation_indices).copy(),
                "n_rows": len(y),
            }
        )
        return (2, 0.2, 0.0)

    def full_fit_stub(
        *,
        x_numeric,
        x_categorical,
        y,
        history_rows,
        category_sizes,
        parameters,
        final_epochs,
        cfg,
        logger,
    ):
        for epoch in range(1, final_epochs + 1):
            history_rows.append(
                {
                    "phase": "final_fit",
                    "epoch": epoch,
                    "train_loss": 0.05,
                    "internal_validation_loss": None,
                    "epoch_seconds": 0.0,
                    "loss_function": "mse",
                }
            )
        model = model_fitting._build_embedding_model(
            category_sizes=category_sizes,
            numeric_dim=x_numeric.shape[1],
            parameters=parameters,
            device=torch.device("cpu"),
        )
        run_captures[-1]["phase_b_rows"] = len(y)
        run_captures[-1]["phase_b_epochs"] = final_epochs
        return model, 0.0

    monkeypatch.setattr(model_fitting, "_determine_embedding_best_epoch", determine_stub)
    monkeypatch.setattr(model_fitting, "_fit_embedding_full_population", full_fit_stub)

    model_fitting.fit_selected_validation_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        run_id="run-fit-split-1",
        force=True,
        logger=_logger(),
    )

    model_fitting.fit_selected_validation_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        run_id="run-fit-split-2",
        force=True,
        logger=_logger(),
    )

    assert len(run_captures) == 2

    first = run_captures[0]
    second = run_captures[1]

    first_fit = first["fit"]
    first_validation = first["validation"]

    assert np.intersect1d(first_fit, first_validation).size == 0
    assert len(first_fit) + len(first_validation) == selected_count
    assert first["phase_b_rows"] == selected_count
    assert first["phase_b_epochs"] == 2

    assert np.array_equal(first["fit"], second["fit"])
    assert np.array_equal(first["validation"], second["validation"])


@pytest.mark.parametrize(
    "target_column",
    ["quantity_reconciled_kg", "value_reconciled_constant_usd"],
)
def test_embedding_bundle_save_reload_reproduces_predictions_and_preserves_state(
    tmp_path: Path,
    target_column: str,
) -> None:
    cfg = _make_cfg(tmp_path, target_column=target_column, seed=13)
    params = _embedding_parameters(max_epochs=3, early_stopping=False)

    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    history_rows: list[dict[str, object]] = []
    model, _ = model_fitting._fit_embedding_full_population(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=history_rows,
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        final_epochs=2,
        cfg=cfg,
        logger=_logger(),
    )

    bundle_path = tmp_path / f"{target_column}_embedding_bundle.pt"
    bundle = {
        "model_name": "embedding_primary",
        "model_type": "embedding_mlp",
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "parameters": params,
        "preprocessing": {
            "numeric_columns": preprocessing["numeric_columns"],
            "categorical_columns": preprocessing["categorical_columns"],
            "numeric_mean": preprocessing["numeric_mean"].tolist(),
            "numeric_std": preprocessing["numeric_std"].tolist(),
            "categorical_mappings": preprocessing["categorical_mappings"],
            "category_sizes": preprocessing["category_sizes"],
            "unknown_category_id": preprocessing["unknown_category_id"],
        },
        "target_transform": "log",
        "final_epochs": 2,
    }
    torch.save(bundle, bundle_path)

    reloaded = torch.load(bundle_path, map_location="cpu", weights_only=False)

    rebuilt = model_fitting._build_embedding_model(
        category_sizes=[int(v) for v in reloaded["preprocessing"]["category_sizes"]],
        numeric_dim=len(reloaded["preprocessing"]["numeric_columns"]),
        parameters=dict(reloaded["parameters"]),
        device=torch.device("cpu"),
    )
    rebuilt.load_state_dict(reloaded["state_dict"])
    rebuilt.eval()

    with torch.no_grad():
        original_predictions = model(
            torch.from_numpy(x_numeric).float(),
            torch.from_numpy(x_categorical).long(),
        ).numpy()
        reloaded_predictions = rebuilt(
            torch.from_numpy(x_numeric).float(),
            torch.from_numpy(x_categorical).long(),
        ).numpy()

    assert np.allclose(original_predictions, reloaded_predictions, atol=1e-6)
    assert set(reloaded["preprocessing"]["categorical_mappings"].keys()) == {
        "exporter_iso",
        "importer_iso",
        "target_cmd",
        "target_hs4",
    }
    assert reloaded["parameters"]["hidden_layer_1"] == params["hidden_layer_1"]
    assert reloaded["parameters"]["hidden_layer_2"] == params["hidden_layer_2"]


def test_transform_embedding_features_handles_missing_and_unseen_categories() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    frame = _training_frame().loc[_training_frame()["training_selected"]].reset_index(drop=True)

    x_train = model_training._build_feature_frame(frame=frame, cfg=cfg)
    preprocessing = model_fitting._fit_embedding_preprocessor(frame=x_train, cfg=cfg)

    probe = x_train.iloc[[0, 1]].copy()
    probe.loc[probe.index[0], "exporter_iso"] = "ZZZ"
    probe.loc[probe.index[1], "importer_iso"] = pd.NA

    _, categorical_ids = model_fitting._transform_embedding_features(
        frame=probe,
        preprocessing=preprocessing,
    )

    assert 0 in categorical_ids[:, 0]
    assert 0 in categorical_ids[:, 1]


def test_log_transforms_and_invalid_values_are_enforced() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    base = _training_frame().head(2).copy()

    missing_feature = base.copy()
    missing_feature["trade_value_reconciled_constant_usd"] = [10.0, np.nan]
    with pytest.raises(RuntimeError, match="missing or non-numeric values"):
        model_training._build_feature_frame(frame=missing_feature, cfg=cfg)

    bad_feature = base.copy()
    bad_feature["trade_value_reconciled_constant_usd"] = [10.0, 0.0]
    with pytest.raises(RuntimeError, match="strictly positive values"):
        model_training._build_feature_frame(frame=bad_feature, cfg=cfg)

    non_finite_target = base.copy()
    non_finite_target["quantity_reconciled_kg"] = [10.0, np.inf]
    with pytest.raises(RuntimeError, match="non-finite values"):
        model_training._build_target(frame=non_finite_target, cfg=cfg)

    bad_target = base.copy()
    bad_target["quantity_reconciled_kg"] = [10.0, 0.0]
    with pytest.raises(RuntimeError, match="strictly positive"):
        model_training._build_target(frame=bad_target, cfg=cfg)

    good_target = base.copy()
    good_target["quantity_reconciled_kg"] = [10.0, 100.0]
    transformed = model_training._build_target(frame=good_target, cfg=cfg)
    recovered = model_training._inverse_target(values=transformed, cfg=cfg)

    assert np.allclose(recovered, np.array([10.0, 100.0]), atol=1e-8)


def test_embedding_predictions_remain_finite_with_extreme_values() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg", seed=17)
    params = _embedding_parameters(max_epochs=3, early_stopping=False)

    extreme = pd.DataFrame(
        [
            {
                "year": 2022,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "target_hs4": "4401",
                "trade_value_reconciled_constant_usd": 1e-3,
                "quantity_reconciled_kg": 1e-2,
                "value_reconciled_constant_usd": 1e-1,
                "training_selected": True,
            },
            {
                "year": 2023,
                "exporter_iso": "USA",
                "importer_iso": "DEU",
                "target_cmd": "440113",
                "target_hs4": "4401",
                "trade_value_reconciled_constant_usd": 1e9,
                "quantity_reconciled_kg": 1e8,
                "value_reconciled_constant_usd": 1e10,
                "training_selected": True,
            },
            {
                "year": 2024,
                "exporter_iso": "BRA",
                "importer_iso": "FRA",
                "target_cmd": "440114",
                "target_hs4": "4401",
                "trade_value_reconciled_constant_usd": 1e6,
                "quantity_reconciled_kg": 1e5,
                "value_reconciled_constant_usd": 1e7,
                "training_selected": True,
            },
        ]
    )

    x = model_training._build_feature_frame(frame=extreme, cfg=cfg)
    y = model_training._build_target(frame=extreme, cfg=cfg)

    preprocessing = model_fitting._fit_embedding_preprocessor(frame=x, cfg=cfg)
    x_numeric, x_categorical = model_fitting._transform_embedding_features(frame=x, preprocessing=preprocessing)

    history_rows: list[dict[str, object]] = []
    model, _ = model_fitting._fit_embedding_full_population(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=history_rows,
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        final_epochs=1,
        cfg=cfg,
        logger=_logger(),
    )

    with torch.no_grad():
        predictions = model(
            torch.from_numpy(x_numeric).float(),
            torch.from_numpy(x_categorical).long(),
        ).numpy()

    assert np.isfinite(predictions).all()


def test_validate_production_bundle_manifest_accepts_direct_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model_fitting,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    reusable, reason, legacy = model_fitting._validate_production_bundle_manifest(
        artifact_path=Path("/tmp/fake-bundle.pkl"),
        manifest_path=Path("/tmp/fake-bundle.manifest.json"),
        expected_payload={"cache_version": 2, "model": {"name": "ridge_primary", "type": "ridge"}},
    )

    assert reusable is True
    assert reason == "matched"
    assert legacy is False


def test_validate_production_bundle_manifest_allows_legacy_v1_when_selection_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}

    def validate_manifest_stub(artifact_path, manifest_path, expected_payload):
        calls["count"] += 1
        if calls["count"] == 1:
            return (False, "semantic fingerprint changed")
        assert expected_payload["cache_version"] == 1
        assert expected_payload["selection"] == {
            "model_name": "ridge_primary",
            "model_type": "ridge",
            "metric": "mae_log",
        }
        return (True, "legacy matched")

    monkeypatch.setattr(model_fitting, "validate_manifest", validate_manifest_stub)
    monkeypatch.setattr(
        model_fitting,
        "read_manifest",
        lambda manifest_path: {
            "semantic_payload": {
                "cache_version": 1,
                "selection": {
                    "model_name": "ridge_primary",
                    "model_type": "ridge",
                    "metric": "mae_log",
                },
            }
        },
    )

    reusable, reason, legacy = model_fitting._validate_production_bundle_manifest(
        artifact_path=Path("/tmp/fake-bundle.pkl"),
        manifest_path=Path("/tmp/fake-bundle.manifest.json"),
        expected_payload={
            "cache_version": 2,
            "model": {"name": "ridge_primary", "type": "ridge"},
            "selection": {"ignored": True},
        },
    )

    assert reusable is True
    assert reason == "legacy fit identity matches"
    assert legacy is True


def test_fit_selected_validation_model_reuses_existing_bundle_without_refit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _training_frame()
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(
        tmp_path,
        target_column="quantity_reconciled_kg",
        selected_model_name="ridge_primary",
        selected_model_type="ridge",
        parameters={"alpha": 1.0},
    )

    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "ridge_primary", "ridge")

    fitted_metadata_path = selected_model_path.parent / cfg.product_path("fitted_model").name
    bundle_path = model_fitting._production_bundle_path(
        output_path=fitted_metadata_path,
        model_name="ridge_primary",
        model_type="ridge",
    )
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "estimator": Ridge(alpha=1.0),
                "target_encoder": None,
                "numeric_columns": ["trade_value_reconciled_constant_usd"],
                "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
                "target_transform": "log",
                "final_iterations": 7,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    monkeypatch.setattr(
        model_fitting,
        "_validate_production_bundle_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched", False),
    )
    monkeypatch.setattr(
        model_fitting,
        "_fitted_model_semantic_payload",
        lambda **kwargs: {"artifact": "validation_fitted_model", "cache_version": 2},
    )
    monkeypatch.setattr(
        model_fitting,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "metadata missing"),
    )
    monkeypatch.setattr(model_fitting, "write_manifest", lambda **kwargs: None)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("refit should not run when bundle is reusable")

    monkeypatch.setattr(model_fitting, "_fit_sklearn_production_model", fail_if_called)

    result = model_fitting.fit_selected_validation_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        run_id="run-fit-reuse",
        force=False,
        logger=_logger(),
    )

    assert result["reused"] is True
    assert result["model_name"] == "ridge_primary"
    assert result["model_type"] == "ridge"
    assert result["final_epochs"] == 7
    assert result["fitted_model_path"] == fitted_metadata_path
    assert result["model_bundle_path"] == bundle_path


def test_fit_selected_validation_model_raises_when_selected_model_not_enabled(
    tmp_path: Path,
) -> None:
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    _training_frame().to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(
        tmp_path,
        target_column="quantity_reconciled_kg",
        selected_model_name="ridge_primary",
        selected_model_type="ridge",
        parameters={"alpha": 1.0},
    )

    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "non_enabled_model", "ridge")

    with pytest.raises(RuntimeError, match="is not enabled"):
        model_fitting.fit_selected_validation_model(
            cfg=cfg,
            training_sample_path=training_sample_path,
            selected_model_path=selected_model_path,
            run_id="run-fit-config-1",
            force=True,
            logger=_logger(),
        )


def test_fit_selected_validation_model_raises_when_selected_model_type_mismatches_config(
    tmp_path: Path,
) -> None:
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    _training_frame().to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(
        tmp_path,
        target_column="quantity_reconciled_kg",
        selected_model_name="ridge_primary",
        selected_model_type="mlp",
        parameters={"max_iter": 5, "early_stopping": False},
    )

    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "ridge_primary", "ridge")

    with pytest.raises(RuntimeError, match="does not match"):
        model_fitting.fit_selected_validation_model(
            cfg=cfg,
            training_sample_path=training_sample_path,
            selected_model_path=selected_model_path,
            run_id="run-fit-config-2",
            force=True,
            logger=_logger(),
        )


def test_fit_selected_validation_model_raises_for_embedding_fallback_role(
    tmp_path: Path,
) -> None:
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    _training_frame().to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(tmp_path, target_column="quantity_reconciled_kg")
    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "embedding_primary", "embedding_mlp")

    with pytest.raises(ValueError, match="Fallback selection must identify a non-embedding model"):
        model_fitting.fit_selected_validation_model(
            cfg=cfg,
            training_sample_path=training_sample_path,
            selected_model_path=selected_model_path,
            run_id="run-fit-config-3",
            force=True,
            logger=_logger(),
            role="fallback",
        )


def test_fit_selected_validation_model_reuse_refreshes_metadata_when_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _training_frame()
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(
        tmp_path,
        target_column="quantity_reconciled_kg",
        selected_model_name="ridge_primary",
        selected_model_type="ridge",
        parameters={"alpha": 1.0},
    )

    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "ridge_primary", "ridge")

    fitted_metadata_path = selected_model_path.parent / cfg.product_path("fitted_model").name
    bundle_path = model_fitting._production_bundle_path(
        output_path=fitted_metadata_path,
        model_name="ridge_primary",
        model_type="ridge",
    )
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "estimator": Ridge(alpha=1.0),
                "target_encoder": None,
                "numeric_columns": ["trade_value_reconciled_constant_usd"],
                "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
                "target_transform": "log",
                "final_iterations": 5,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    monkeypatch.setattr(
        model_fitting,
        "_validate_production_bundle_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched", False),
    )
    monkeypatch.setattr(
        model_fitting,
        "_fitted_model_semantic_payload",
        lambda **kwargs: {"artifact": "validation_fitted_model", "cache_version": 2},
    )
    monkeypatch.setattr(
        model_fitting,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (False, "metadata stale"),
    )

    captured = {"called": False}

    def write_metadata_stub(**kwargs):
        captured["called"] = True

    monkeypatch.setattr(model_fitting, "_write_fitted_model_metadata", write_metadata_stub)

    result = model_fitting.fit_selected_validation_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        run_id="run-fit-reuse-refresh-metadata",
        force=False,
        logger=_logger(),
    )

    assert result["reused"] is True
    assert captured["called"] is True


def test_fit_selected_validation_model_reuse_migrates_legacy_bundle_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _training_frame()
    training_sample_path = tmp_path / "inputs" / "training_sample.parquet"
    training_sample_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(training_sample_path, index=False)

    cfg = _make_cfg(
        tmp_path,
        target_column="quantity_reconciled_kg",
        selected_model_name="ridge_primary",
        selected_model_type="ridge",
        parameters={"alpha": 1.0},
    )

    selected_model_path = cfg.product_path("selected_model")
    _write_selected_model(selected_model_path, "ridge_primary", "ridge")

    fitted_metadata_path = selected_model_path.parent / cfg.product_path("fitted_model").name
    bundle_path = model_fitting._production_bundle_path(
        output_path=fitted_metadata_path,
        model_name="ridge_primary",
        model_type="ridge",
    )
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "estimator": Ridge(alpha=1.0),
                "target_encoder": None,
                "numeric_columns": ["trade_value_reconciled_constant_usd"],
                "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
                "target_transform": "log",
                "final_iterations": 9,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    monkeypatch.setattr(
        model_fitting,
        "_validate_production_bundle_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "legacy fit identity matches", True),
    )
    monkeypatch.setattr(
        model_fitting,
        "_fitted_model_semantic_payload",
        lambda **kwargs: {"artifact": "validation_fitted_model", "cache_version": 2},
    )
    monkeypatch.setattr(
        model_fitting,
        "validate_manifest",
        lambda artifact_path, manifest_path, expected_payload: (True, "matched"),
    )

    writes = {"count": 0}

    def write_manifest_stub(**kwargs):
        writes["count"] += 1

    monkeypatch.setattr(model_fitting, "write_manifest", write_manifest_stub)

    result = model_fitting.fit_selected_validation_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        run_id="run-fit-reuse-legacy",
        force=False,
        logger=_logger(),
    )

    assert result["reused"] is True
    assert writes["count"] == 1


def test_selection_evidence_maps_expected_fields_and_casts_value() -> None:
    selected_model = {
        "model_name": "ridge_primary",
        "model_type": "ridge",
        "selection_metric": "mae_log",
        "selection_direction": "minimize",
        "selection_value": "0.125",
    }

    evidence = model_fitting._selection_evidence(selected_model)

    assert evidence == {
        "model_name": "ridge_primary",
        "model_type": "ridge",
        "metric": "mae_log",
        "direction": "minimize",
        "value": 0.125,
    }


def test_production_bundle_path_uses_pt_for_embedding_and_pkl_otherwise(tmp_path: Path) -> None:
    output_path = tmp_path / "products" / "target_fitted_model.parquet"

    embedding_path = model_fitting._production_bundle_path(
        output_path=output_path,
        model_name="embedding_primary",
        model_type="embedding_mlp",
    )
    ridge_path = model_fitting._production_bundle_path(
        output_path=output_path,
        model_name="ridge_primary",
        model_type="ridge",
    )

    assert embedding_path == tmp_path / "products" / "production" / "embedding_primary" / "model.pt"
    assert ridge_path == tmp_path / "products" / "production" / "ridge_primary" / "model.pkl"


def test_embedding_dimensions_follow_configured_order() -> None:
    dimensions = model_fitting._embedding_dimensions(
        parameters={
            "exporter_embedding_dim": "3",
            "importer_embedding_dim": 4,
            "product_embedding_dim": 5,
            "hs4_embedding_dim": 6,
        }
    )

    assert dimensions == [3, 4, 5, 6]


def test_read_selected_model_returns_expected_contract(tmp_path: Path) -> None:
    selected_path = tmp_path / "selected.parquet"
    _write_selected_model(selected_path, "ridge_primary", "ridge")

    selected = model_fitting._read_selected_model(selected_model_path=selected_path)

    assert selected["model_name"] == "ridge_primary"
    assert selected["model_type"] == "ridge"
    assert selected["selection_metric"] == "mae_log"
    assert selected["selection_direction"] == "minimize"
    assert selected["selection_value"] == 0.123


def test_read_selected_model_raises_when_row_count_not_one(tmp_path: Path) -> None:
    selected_path = tmp_path / "selected_multi.parquet"
    pd.DataFrame(
        [
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "selection_metric": "mae_log",
                "selection_direction": "minimize",
                "selection_value": 0.1,
            },
            {
                "model_name": "mlp_primary",
                "model_type": "mlp",
                "selection_metric": "mae_log",
                "selection_direction": "minimize",
                "selection_value": 0.2,
            },
        ]
    ).to_parquet(selected_path, index=False)

    with pytest.raises(RuntimeError, match="must contain exactly one row"):
        model_fitting._read_selected_model(selected_model_path=selected_path)


def test_read_selected_model_raises_on_missing_fields(tmp_path: Path) -> None:
    selected_path = tmp_path / "selected_missing.parquet"
    pd.DataFrame(
        [
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "selection_metric": None,
                "selection_direction": "minimize",
                "selection_value": 0.1,
            }
        ]
    ).to_parquet(selected_path, index=False)

    with pytest.raises(RuntimeError, match="missing model-selection fields"):
        model_fitting._read_selected_model(selected_model_path=selected_path)


def test_validate_embedding_bundle_raises_when_required_fields_missing(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bad_embedding_bundle.pt"
    torch.save(
        {
            "model_name": "embedding_primary",
            "model_type": "embedding_mlp",
            "parameters": _embedding_parameters(),
            # Intentionally missing state_dict, preprocessing, target_transform, final_epochs
        },
        bundle_path,
    )

    with pytest.raises(RuntimeError, match="missing required field"):
        model_fitting._validate_embedding_bundle(bundle_path=bundle_path)


def test_validate_sklearn_bundle_raises_when_required_fields_missing(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bad_sklearn_bundle.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "estimator": Ridge(alpha=1.0),
                # Missing numeric_columns, categorical_columns, target_transform
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    with pytest.raises(RuntimeError, match="missing required field"):
        model_fitting._validate_sklearn_bundle(bundle_path=bundle_path)


def test_validate_sklearn_bundle_raises_when_estimator_has_no_predict(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bad_sklearn_estimator.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "estimator": {"not": "an estimator"},
                "numeric_columns": ["trade_value_reconciled_constant_usd"],
                "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
                "target_transform": "log",
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    with pytest.raises(RuntimeError, match="does not expose predict"):
        model_fitting._validate_sklearn_bundle(bundle_path=bundle_path)


@pytest.mark.parametrize(
    "target_column",
    ["quantity_reconciled_kg", "value_reconciled_constant_usd"],
)
def test_sklearn_bundle_save_reload_reproduces_predictions_and_preserves_state(
    tmp_path: Path,
    target_column: str,
) -> None:
    cfg = _make_cfg(
        tmp_path,
        target_column=target_column,
        seed=29,
        selected_model_name="ridge_primary",
        selected_model_type="ridge",
        parameters={"alpha": 1.0},
    )

    selected = _training_frame().loc[_training_frame()["training_selected"]].reset_index(drop=True)
    x_all = model_training._build_feature_frame(frame=selected, cfg=cfg)
    y_all = model_training._build_target(frame=selected, cfg=cfg)

    fitted = model_fitting._fit_sklearn_production_model(
        x_all=x_all,
        y_all=y_all,
        model_type="ridge",
        parameters={"alpha": 1.0},
        cfg=cfg,
        logger=_logger(),
    )

    numeric_columns = list(cfg.model.features.numeric.keys())
    categorical_columns = list(cfg.model.features.categorical)

    train_parts = [x_all[numeric_columns].to_numpy(dtype=float)]
    if categorical_columns:
        encoded = fitted["target_encoder"].transform(x_all[categorical_columns])
        train_parts.append(np.asarray(encoded, dtype=float))
    x_encoded = np.column_stack(train_parts)

    original_predictions = fitted["estimator"].predict(x_encoded)

    bundle_path = tmp_path / f"{target_column}_ridge_bundle.pkl"
    bundle = {
        "model_name": "ridge_primary",
        "model_type": "ridge",
        "estimator": fitted["estimator"],
        "target_encoder": fitted["target_encoder"],
        "numeric_columns": fitted["numeric_columns"],
        "categorical_columns": fitted["categorical_columns"],
        "numeric_transforms": {
            name: feature_cfg.transform
            for name, feature_cfg in cfg.model.features.numeric.items()
        },
        "target_column": cfg.model.target.column,
        "target_transform": cfg.model.target.transform,
        "parameters": {"alpha": 1.0},
        "training_rows": len(selected),
        "training_data_sha256": "synthetic-test-fingerprint",
        "random_seed": cfg.model.random_seed,
    }

    with bundle_path.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)

    with bundle_path.open("rb") as handle:
        reloaded = pickle.load(handle)

    reloaded_parts = [x_all[reloaded["numeric_columns"]].to_numpy(dtype=float)]
    if reloaded["categorical_columns"]:
        reloaded_encoded = reloaded["target_encoder"].transform(
            x_all[reloaded["categorical_columns"]]
        )
        reloaded_parts.append(np.asarray(reloaded_encoded, dtype=float))
    reloaded_encoded_x = np.column_stack(reloaded_parts)

    reloaded_predictions = reloaded["estimator"].predict(reloaded_encoded_x)

    assert np.allclose(original_predictions, reloaded_predictions, atol=1e-8)
    assert reloaded["target_column"] == target_column
    assert reloaded["target_transform"] == "log"
    assert reloaded["numeric_columns"] == ["trade_value_reconciled_constant_usd"]
    assert reloaded["categorical_columns"] == [
        "exporter_iso",
        "importer_iso",
        "target_cmd",
        "target_hs4",
    ]
    assert reloaded["target_encoder"] is not None
    assert reloaded["parameters"]["alpha"] == 1.0
    assert reloaded["training_rows"] == len(selected)


def test_validate_embedding_bundle_accepts_reloadable_valid_bundle(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, target_column="quantity_reconciled_kg", seed=31)
    params = _embedding_parameters(max_epochs=2, early_stopping=False)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    model, _ = model_fitting._fit_embedding_full_population(
        x_numeric=x_numeric,
        x_categorical=x_categorical,
        y=y,
        history_rows=[],
        category_sizes=preprocessing["category_sizes"],
        parameters=params,
        final_epochs=1,
        cfg=cfg,
        logger=_logger(),
    )

    bundle_path = tmp_path / "valid_embedding_bundle.pt"
    torch.save(
        {
            "model_name": "embedding_primary",
            "model_type": "embedding_mlp",
            "state_dict": {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            },
            "parameters": params,
            "preprocessing": {
                "numeric_columns": preprocessing["numeric_columns"],
                "categorical_columns": preprocessing["categorical_columns"],
                "numeric_mean": preprocessing["numeric_mean"].tolist(),
                "numeric_std": preprocessing["numeric_std"].tolist(),
                "categorical_mappings": preprocessing["categorical_mappings"],
                "category_sizes": preprocessing["category_sizes"],
                "unknown_category_id": preprocessing["unknown_category_id"],
            },
            "target_transform": "log",
            "final_epochs": 1,
        },
        bundle_path,
    )

    model_fitting._validate_embedding_bundle(bundle_path=bundle_path)


def test_validate_sklearn_bundle_accepts_estimator_with_predict(tmp_path: Path) -> None:
    bundle_path = tmp_path / "valid_sklearn_bundle.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(
            {
                "model_name": "ridge_primary",
                "model_type": "ridge",
                "estimator": Ridge(alpha=1.0),
                "numeric_columns": ["trade_value_reconciled_constant_usd"],
                "categorical_columns": ["exporter_iso", "importer_iso", "target_cmd", "target_hs4"],
                "target_transform": "log",
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    model_fitting._validate_sklearn_bundle(bundle_path=bundle_path)


def test_fit_sklearn_raises_when_no_features_are_configured() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    cfg.model.features.numeric = {}
    cfg.model.features.categorical = []

    with pytest.raises(RuntimeError, match="No configured model features"):
        model_fitting._fit_sklearn_production_model(
            x_all=pd.DataFrame(index=range(3)),
            y_all=np.array([1.0, 2.0, 3.0]),
            model_type="ridge",
            parameters={"alpha": 1.0},
            cfg=cfg,
            logger=_logger(),
        )


def test_build_feature_frame_rejects_unsupported_feature_transform() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    cfg.model.features.numeric["trade_value_reconciled_constant_usd"].transform = "square"

    with pytest.raises(RuntimeError, match="Unsupported numeric feature transform"):
        model_training._build_feature_frame(frame=_training_frame(), cfg=cfg)


def test_build_target_rejects_unsupported_target_transform() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    cfg.model.target.transform = "square"

    with pytest.raises(RuntimeError, match="Unsupported model target transform"):
        model_training._build_target(frame=_training_frame(), cfg=cfg)


def test_inverse_target_without_log_transform_returns_values_unchanged() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    cfg.model.target.transform = "none"
    values = np.array([1.0, 10.0, 100.0])

    recovered = model_training._inverse_target(values=values, cfg=cfg)

    assert np.array_equal(recovered, values)


def test_embedding_preprocessor_rejects_missing_numeric_columns() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")

    with pytest.raises(KeyError):
        model_fitting._fit_embedding_preprocessor(
            frame=pd.DataFrame({"exporter_iso": ["DEU"]}),
            cfg=cfg,
        )


def test_phase_a_split_rejects_overlap_between_fit_and_validation_indices() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    params = _embedding_parameters(max_epochs=2, early_stopping=False)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    with pytest.raises(RuntimeError, match="populations overlap"):
        model_fitting._determine_embedding_best_epoch(
            x_numeric=x_numeric,
            x_categorical=x_categorical,
            y=y,
            history_rows=[],
            fitting_indices=np.array([0, 1, 2]),
            validation_indices=np.array([2, 3]),
            category_sizes=preprocessing["category_sizes"],
            parameters=params,
            cfg=cfg,
            logger=_logger(),
        )


def test_phase_a_split_rejects_indices_outside_population() -> None:
    cfg = _make_cfg(Path("/tmp"), target_column="quantity_reconciled_kg")
    params = _embedding_parameters(max_epochs=2, early_stopping=False)
    x_numeric, x_categorical, y, preprocessing = _embedding_arrays(cfg)

    with pytest.raises(RuntimeError, match="fall outside"):
        model_fitting._determine_embedding_best_epoch(
            x_numeric=x_numeric,
            x_categorical=x_categorical,
            y=y,
            history_rows=[],
            fitting_indices=np.array([0, 1]),
            validation_indices=np.array([10, 11]),
            category_sizes=preprocessing["category_sizes"],
            parameters=params,
            cfg=cfg,
            logger=_logger(),
        )
