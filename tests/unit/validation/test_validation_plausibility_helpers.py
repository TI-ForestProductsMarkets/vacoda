from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from vacoda.config.steps.validation import ValidationQuantityPlausibilityConfig
from vacoda.steps.validation import plausibility
from vacoda.steps.validation.plausibility import (
    _calibration_edges,
    _calibration_path,
)


@dataclass(frozen=True)
class _Target:
    column: str = "observed"
    transform: str = "none"


@dataclass(frozen=True)
class _Features:
    numeric: dict | None = None
    categorical: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.numeric is None:
            object.__setattr__(self, "numeric", {})


@dataclass(frozen=True)
class _Validation:
    strategy: str = "expanding_window"
    year_column: str = "year"
    minimum_training_years: int = 1


@dataclass(frozen=True)
class _Model:
    enable: bool = True
    type: str = "ridge"
    parameters: dict | None = None

    def __post_init__(self) -> None:
        if self.parameters is None:
            object.__setattr__(self, "parameters", {})


class _Models:
    def enabled(self) -> dict[str, _Model]:
        return {"ridge": _Model()}


def _logger() -> SimpleNamespace:
    return SimpleNamespace(info=lambda *args, **kwargs: None)


def test_calibration_edges_returns_group_edges_when_enough_rows() -> None:
    prediction = np.array([10, 12, 14, 16, 18, 20, 22, 24], dtype=float)

    edges = _calibration_edges(
        prediction,
        max_size_groups=4,
        min_calibration_rows=2,
    )

    assert edges[0] == 0.0
    assert np.isinf(edges[-1])
    assert len(edges) >= 3


def test_calibration_edges_falls_back_to_single_group_when_too_few_rows() -> None:
    prediction = np.array([100.0, 101.0], dtype=float)

    edges = _calibration_edges(
        prediction,
        max_size_groups=10,
        min_calibration_rows=3,
    )

    assert np.array_equal(edges, np.array([0.0, np.inf]))


def test_calibration_path_uses_target_h5_label(tmp_path: Path) -> None:
    cfg = type("Cfg", (), {"scope": type("Scope", (), {"target_hs": "H5"})()})()

    assert _calibration_path(cfg=cfg, directory=tmp_path, label="quantity") == tmp_path / "target_h5_quantity_plausibility.parquet"
    assert _calibration_path(cfg=cfg, directory=tmp_path, label="value") == tmp_path / "target_h5_value_plausibility.parquet"


def test_calibration_edges_minimum_rows_is_at_least_one() -> None:
    prediction = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)

    edges = _calibration_edges(
        prediction,
        max_size_groups=4,
        min_calibration_rows=0,
    )

    assert edges[0] == 0.0
    assert np.isinf(edges[-1])


def test_calibration_edges_uses_unique_quantiles() -> None:
    prediction = np.ones(8, dtype=float)

    edges = _calibration_edges(
        prediction,
        max_size_groups=4,
        min_calibration_rows=1,
    )

    assert edges[0] == 0.0
    assert np.isinf(edges[-1])


def test_calibration_edges_handles_empty_prediction() -> None:
    edges = _calibration_edges(
        np.array([], dtype=float),
        max_size_groups=4,
        min_calibration_rows=2,
    )

    assert np.array_equal(edges, np.array([0.0, np.inf]))


@pytest.mark.parametrize(
    ("residuals", "expected_residuals", "cdf_before", "cdf_at", "cdf_mid"),
    [
        pytest.param(
            [-2.0, -1.0, 0.0, 1.0, 2.0],
            [-2.0, -1.0, 0.0, 1.0, 2.0],
            [0.0, 0.2, 0.4, 0.6, 0.8],
            [0.2, 0.4, 0.6, 0.8, 1.0],
            [0.1, 0.3, 0.5, 0.7, 0.9],
            id="distinct-residuals",
        ),
        pytest.param(
            [-2.0, -1.0, -1.0, 0.0, 2.0],
            [-2.0, -1.0, 0.0, 2.0],
            [0.0, 0.2, 0.6, 0.8],
            [0.2, 0.6, 0.8, 1.0],
            [0.1, 0.4, 0.7, 0.9],
            id="tied-residuals-aggregate-mass",
        ),
    ],
)
def test_calibration_reference_aggregates_tied_residuals_and_builds_midpoint_cdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    residuals: list[float],
    expected_residuals: list[float],
    cdf_before: list[float],
    cdf_at: list[float],
    cdf_mid: list[float],
) -> None:
    residual_array = np.array(residuals, dtype=float)
    holdout = pd.DataFrame({"observed": np.exp(residual_array)})
    monkeypatch.setattr(
        plausibility,
        "_load_calibration_fold",
        lambda **kwargs: (2024, pd.DataFrame({"observed": [1.0]}), holdout),
    )
    monkeypatch.setattr(
        plausibility,
        "_predict_calibration_fold",
        lambda **kwargs: np.ones(len(holdout), dtype=float),
    )

    model_cfg = SimpleNamespace(
        model=SimpleNamespace(
            target=_Target(),
            features=_Features(),
            validation=_Validation(),
            models=_Models(),
            random_seed=42,
            training_sample=SimpleNamespace(max_normalized_uv_distance_mad=5.0),
        )
    )
    cfg = SimpleNamespace(
        quantity_plausibility=ValidationQuantityPlausibilityConfig(
            max_size_groups=1,
            exclude_latest_years=0,
            nominal_outside_rate=0.1,
            min_expected_rows_per_tail=1,
        )
    )
    training_sample_path = tmp_path / "training_sample.parquet"
    training_sample_path.write_bytes(b"fingerprint fixture")
    calibration_path = tmp_path / "quantity_calibration.parquet"

    with duckdb.connect() as con:
        plausibility._build_or_reuse_calibration(
            cfg=cfg,
            model_cfg=model_cfg,
            con=con,
            training_sample_path=training_sample_path,
            calibration_path=calibration_path,
            selected_model_name="ridge",
            label="quantity",
            force=True,
            logger=_logger(),
        )

    reference = pd.read_parquet(calibration_path).sort_values("residual")
    assert len(reference) == len(expected_residuals)
    np.testing.assert_allclose(reference["residual"], expected_residuals, atol=1e-12)
    np.testing.assert_allclose(reference["cdf_before"], cdf_before)
    np.testing.assert_allclose(reference["cdf_at"], cdf_at)
    np.testing.assert_allclose(reference["cdf_mid"], cdf_mid)
    assert set(reference["calibration_rows"]) == {len(residuals)}