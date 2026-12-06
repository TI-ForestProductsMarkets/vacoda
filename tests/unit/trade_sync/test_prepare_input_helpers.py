from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.trade_sync import prepare_input


def test_valid_output_checks_file_and_size(tmp_path: Path) -> None:
    missing = tmp_path / "missing.parquet"
    assert prepare_input.valid_output(missing) is False

    empty = tmp_path / "empty.parquet"
    empty.write_bytes(b"")
    assert prepare_input.valid_output(empty) is False

    non_empty = tmp_path / "non_empty.parquet"
    non_empty.write_bytes(b"abc")
    assert prepare_input.valid_output(non_empty) is True


def test_prepare_trade_sync_input_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        product_path=lambda name: tmp_path / "prepared_input.parquet",
        output_dir=lambda: tmp_path / "out",
        engine=SimpleNamespace(threads=2),
    )

    with pytest.raises(FileNotFoundError, match="source parquet not found"):
        prepare_input.prepare_trade_sync_input(
            cfg=cfg,
            input_path=tmp_path / "does_not_exist.parquet",
            run_id="run-ts-prepare-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_prepare_trade_sync_input_reuses_when_checkpoint_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "input.parquet"
    input_path.write_bytes(b"x")
    output_path = tmp_path / "prepared_input.parquet"

    cfg = SimpleNamespace(
        product_path=lambda name: output_path,
        output_dir=lambda: tmp_path / "out",
        engine=SimpleNamespace(threads=2),
    )

    monkeypatch.setattr(prepare_input, "semantic_config_fingerprint", lambda **_: {"sha256": "cfg"})
    monkeypatch.setattr(prepare_input, "file_fingerprint", lambda *args, **kwargs: {"sha256": "in"})
    monkeypatch.setattr(prepare_input, "validate_local_checkpoint", lambda **_: (True, "matched"))

    result = prepare_input.prepare_trade_sync_input(
        cfg=cfg,
        input_path=input_path,
        run_id="run-ts-prepare-2",
        force=False,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "reused"
    assert result["prepared_input_path"] == output_path
    assert result["ready_for_bilateral_pairs"] is True