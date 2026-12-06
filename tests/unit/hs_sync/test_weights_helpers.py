from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from vacoda.steps.hs_sync import weights


def _cfg(tmp_path: Path, *, enabled: bool = True) -> SimpleNamespace:
    coverage_path = tmp_path / "source_code_coverage.csv"
    equal_split_path = tmp_path / "equal_split_weights.csv"
    complete_path = tmp_path / "complete_mapping_weights.csv"
    audit_path = tmp_path / "complete_mapping_weights.audit.csv"

    return SimpleNamespace(
        weights=SimpleNamespace(
            enabled=enabled,
            target_hs="H5",
            write=SimpleNamespace(overwrite=True),
        ),
        weights_input_coverage_path=lambda: coverage_path,
        weights_equal_split_weights_path=lambda: equal_split_path,
        weights_complete_mapping_weights_path=lambda: complete_path,
        weights_complete_mapping_audit_path=lambda: audit_path,
    )


def test_run_complete_mapping_weights_returns_disabled_when_not_enabled(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, enabled=False)

    result = weights.run_complete_mapping_weights(
        cfg=cfg,
        run_id="run-hs-weights-1",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "disabled"
    assert result["run_id"] == "run-hs-weights-1"


def test_run_complete_mapping_weights_raises_when_coverage_missing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, enabled=True)
    cfg.weights_equal_split_weights_path().write_text("x", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="source-code coverage"):
        weights.run_complete_mapping_weights(
            cfg=cfg,
            run_id="run-hs-weights-2",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_complete_mapping_weights_happy_path_returns_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path, enabled=True)
    cfg.weights_input_coverage_path().write_text("x", encoding="utf-8")
    cfg.weights_equal_split_weights_path().write_text("x", encoding="utf-8")

    source_code_coverage_df = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "target_codes": "101001",
                "conversion_need": "easy_without_weights",
            }
        ]
    )
    allocation_weights_df = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "target_cmd": "101001",
                "allocation_weight": 1.0,
            }
        ]
    )

    def fake_read_csv(path, dtype=None):
        if Path(path) == cfg.weights_input_coverage_path():
            return source_code_coverage_df
        return allocation_weights_df

    monkeypatch.setattr(weights.pd, "read_csv", fake_read_csv)

    complete_weights = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "target_hs": "H5",
                "target_cmd": "101001",
                "allocation_weight": 1.0,
            }
        ]
    )
    complete_audit = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "status": "pass",
            }
        ]
    )

    monkeypatch.setattr(
        weights,
        "build_complete_mapping_weight_table",
        lambda source_code_coverage, allocation_weights: SimpleNamespace(
            weights=complete_weights,
            audit=complete_audit,
        ),
    )

    monkeypatch.setattr(
        weights,
        "write_complete_mapping_weight_outputs",
        lambda **_: {
            "complete_weights": cfg.weights_complete_mapping_weights_path(),
            "complete_weights_audit": cfg.weights_complete_mapping_audit_path(),
        },
    )

    result = weights.run_complete_mapping_weights(
        cfg=cfg,
        run_id="run-hs-weights-3",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["audit_passed"] is True
    assert result["n_weight_rows"] == 1
    assert result["n_audit_rows"] == 1
    assert result["n_failed_audit_rows"] == 0