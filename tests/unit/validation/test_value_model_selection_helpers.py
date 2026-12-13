from __future__ import annotations

from pathlib import Path

import pandas as pd

from vacoda.steps.validation import value_model_selection


def test_reusable_returns_validate_manifest_boolean(monkeypatch) -> None:
    monkeypatch.setattr(
        value_model_selection,
        "validate_manifest",
        lambda **_: (True, "matched"),
    )

    result = value_model_selection._reusable(
        path=Path("/tmp/fake.parquet"),
        payload={"k": "v"},
    )

    assert result is True


def test_save_writes_parquet_and_manifest(monkeypatch, tmp_path: Path) -> None:
    frame = pd.DataFrame([{"a": 1}, {"a": 2}])
    out = tmp_path / "artifact.parquet"
    captured = {}

    def fake_write_manifest(manifest_path, artifact_name, semantic_payload, artifact_path):
        captured["manifest_path"] = manifest_path
        captured["artifact_name"] = artifact_name
        captured["semantic_payload"] = semantic_payload
        captured["artifact_path"] = artifact_path

    monkeypatch.setattr(
        value_model_selection,
        "write_manifest",
        fake_write_manifest,
    )

    value_model_selection._save(
        frame=frame,
        path=out,
        payload={"x": 1},
        artifact_name="value_candidate_predictions",
    )

    assert out.exists()
    read_back = pd.read_parquet(out)
    assert len(read_back) == 2
    assert captured["artifact_name"] == "value_candidate_predictions"
    assert captured["semantic_payload"] == {"x": 1}
    assert captured["artifact_path"] == out