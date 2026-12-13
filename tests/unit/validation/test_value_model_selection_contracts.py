from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from vacoda.steps.validation import value_model_selection


@dataclass(frozen=True)
class _Target:
    column: str
    transform: str = "log"


@dataclass(frozen=True)
class _Features:
    numeric: tuple[str, ...] = ("quantity_reconciled_kg",)


@dataclass(frozen=True)
class _Validation:
    strategy: str = "expanding_window"


@dataclass(frozen=True)
class _CandidateModel:
    enable: bool
    type: str
    parameters: dict


class _CandidateSet:
    def __init__(self, models: dict[str, _CandidateModel]):
        self._models = models

    def enabled(self) -> dict[str, _CandidateModel]:
        return {name: model for name, model in self._models.items() if model.enable}


def _cfg(tmp_path: Path) -> SimpleNamespace:
    value_model = SimpleNamespace(
        target=_Target(column="trade_value_reconciled_constant_usd"),
        features=_Features(),
        validation=_Validation(),
        random_seed=42,
        models=_CandidateSet(
            {
                "ridge": _CandidateModel(enable=True, type="ridge", parameters={"alpha": 1.0}),
                "hgb": _CandidateModel(enable=True, type="hist_gradient_boosting", parameters={"max_iter": 10}),
            }
        ),
    )

    return SimpleNamespace(
        value_model=value_model,
        quantity_plausibility=SimpleNamespace(exclude_latest_years=1),
        engine=SimpleNamespace(threads=2),
        product_path=lambda product: tmp_path / f"{product}.parquet",
    )


def test_compare_and_select_value_model_reuse_returns_required_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = _cfg(tmp_path)
    selected_model_path = tmp_path / "model" / "selected.parquet"
    selected_model_path.parent.mkdir(parents=True, exist_ok=True)
    training_sample_path = tmp_path / "training_sample.parquet"
    training_sample_path.write_text("x", encoding="utf-8")

    monkeypatch.setattr(
        value_model_selection,
        "replace",
        lambda obj, **changes: SimpleNamespace(model=obj.value_model),
    )
    monkeypatch.setattr(value_model_selection, "_reusable", lambda path, payload: True)

    result = value_model_selection.compare_and_select_value_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert "value_model_predictions_path" in result
    assert "value_selected_model_path" in result
    assert result["value_model_predictions_path"].name == "value_model_predictions.parquet"
    assert result["value_selected_model_path"].name == "value_selected_model.parquet"


def test_compare_and_select_value_model_rebuild_returns_required_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg = _cfg(tmp_path)
    selected_model_path = tmp_path / "model" / "selected.parquet"
    selected_model_path.parent.mkdir(parents=True, exist_ok=True)
    training_sample_path = tmp_path / "training_sample.parquet"
    training_sample_path.write_text("x", encoding="utf-8")

    holdout = pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "trade_value_reconciled_constant_usd": 100.0,
            },
            {
                "year": 2024,
                "exporter_iso": "USA",
                "importer_iso": "DEU",
                "target_cmd": "440112",
                "trade_value_reconciled_constant_usd": 120.0,
            },
        ]
    )
    training = holdout.copy()

    monkeypatch.setattr(
        value_model_selection,
        "replace",
        lambda obj, **changes: SimpleNamespace(model=obj.value_model),
    )
    monkeypatch.setattr(value_model_selection, "_reusable", lambda path, payload: False)
    monkeypatch.setattr(value_model_selection, "write_manifest", lambda **kwargs: None)
    monkeypatch.setattr(
        value_model_selection,
        "_load_calibration_fold",
        lambda **kwargs: (2024, training, holdout),
    )
    monkeypatch.setattr(
        value_model_selection,
        "_predict_calibration_fold",
        lambda **kwargs: pd.Series([102.0, 115.0]),
    )

    result = value_model_selection.compare_and_select_value_model(
        cfg=cfg,
        training_sample_path=training_sample_path,
        selected_model_path=selected_model_path,
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert "value_model_predictions_path" in result
    assert "value_selected_model_path" in result
    assert result["value_model_predictions_path"].is_file()
    assert result["value_selected_model_path"].is_file()