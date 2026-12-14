from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.quantity import synchronize


def _cfg(tmp_path: Path, *, method: str = "data_driven", use_gross: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        product_path=lambda name: tmp_path / "synchronized_quantity.parquet",
        output_dir=lambda: tmp_path / "out",
        engine=SimpleNamespace(threads=2),
        method=SimpleNamespace(
            kg_reconciliation=SimpleNamespace(
                source_selection=SimpleNamespace(method=method),
            ),
            gross_weight=SimpleNamespace(use_as_quantity_proxy=use_gross),
        ),
    )


def test_synchronize_quantity_raises_when_prepared_input_missing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    evidence_path = tmp_path / "evidence.parquet"
    evidence_path.write_bytes(b"x")

    with pytest.raises(FileNotFoundError, match="Prepared Quantity input parquet not found"):
        synchronize.synchronize_quantity(
            cfg=cfg,
            prepared_input_path=tmp_path / "missing.parquet",
            reconciliation_evidence_path=evidence_path,
            run_id="run-quantity-sync-1",
            force=False,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_synchronize_quantity_raises_when_evidence_missing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    prepared_path = tmp_path / "prepared.parquet"
    prepared_path.write_bytes(b"x")

    with pytest.raises(FileNotFoundError, match="reconciliation evidence parquet not found"):
        synchronize.synchronize_quantity(
            cfg=cfg,
            prepared_input_path=prepared_path,
            reconciliation_evidence_path=tmp_path / "missing_evidence.parquet",
            run_id="run-quantity-sync-2",
            force=False,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_synchronize_quantity_rejects_non_data_driven_method(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, method="rule_based")
    prepared_path = tmp_path / "prepared.parquet"
    evidence_path = tmp_path / "evidence.parquet"
    prepared_path.write_bytes(b"x")
    evidence_path.write_bytes(b"x")

    with pytest.raises(ValueError, match="Unsupported Quantity source-selection method"):
        synchronize.synchronize_quantity(
            cfg=cfg,
            prepared_input_path=prepared_path,
            reconciliation_evidence_path=evidence_path,
            run_id="run-quantity-sync-3",
            force=False,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_synchronize_quantity_rejects_gross_weight_proxy(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, method="data_driven", use_gross=True)
    prepared_path = tmp_path / "prepared.parquet"
    evidence_path = tmp_path / "evidence.parquet"
    prepared_path.write_bytes(b"x")
    evidence_path.write_bytes(b"x")

    with pytest.raises(ValueError, match="diagnostic-only"):
        synchronize.synchronize_quantity(
            cfg=cfg,
            prepared_input_path=prepared_path,
            reconciliation_evidence_path=evidence_path,
            run_id="run-quantity-sync-4",
            force=False,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )