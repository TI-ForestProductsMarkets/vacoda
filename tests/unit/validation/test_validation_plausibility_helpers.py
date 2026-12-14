from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from vacoda.steps.validation.plausibility import (
    _calibration_edges,
    _calibration_path,
)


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