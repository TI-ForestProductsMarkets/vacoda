from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.quantity import prepare_input


def test_quote_identifier_escapes_double_quotes() -> None:
    assert prepare_input._quote_identifier('a"b') == '"a""b"'


def test_validate_required_columns_raises_on_missing() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_input._validate_required_columns({"quantity", "target_hs"})


def test_prepare_quantity_input_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        product_path=lambda name: tmp_path / "prepared_input.parquet",
        output_dir=lambda: tmp_path / "out",
        method=SimpleNamespace(
            kg_reconciliation=SimpleNamespace(
                quantity_unit="kg",
                require_positive_values=True,
            )
        ),
        engine=SimpleNamespace(threads=2),
    )

    with pytest.raises(FileNotFoundError, match="input parquet not found"):
        prepare_input.prepare_quantity_input(
            cfg=cfg,
            input_path=tmp_path / "missing.parquet",
            run_id="run-quantity-prepare-1",
            force=False,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_prepare_quantity_input_reuses_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.parquet"
    input_path.write_bytes(b"x")
    output_path = tmp_path / "prepared_input.parquet"

    cfg = SimpleNamespace(
        product_path=lambda name: output_path,
        output_dir=lambda: tmp_path / "out",
        method=SimpleNamespace(
            kg_reconciliation=SimpleNamespace(
                quantity_unit="kg",
                require_positive_values=True,
            )
        ),
        engine=SimpleNamespace(threads=2),
    )

    monkeypatch.setattr(prepare_input, "semantic_config_fingerprint", lambda **_: {"sha256": "cfg"})
    monkeypatch.setattr(prepare_input, "file_fingerprint", lambda *args, **kwargs: {"sha256": "in"})
    monkeypatch.setattr(prepare_input, "validate_local_checkpoint", lambda **_: (True, "matched"))

    result = prepare_input.prepare_quantity_input(
        cfg=cfg,
        input_path=input_path,
        run_id="run-quantity-prepare-2",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "reused"
    assert result["prepared_input_path"] == output_path
    assert result["ready_for_reconciliation_evidence"] is True