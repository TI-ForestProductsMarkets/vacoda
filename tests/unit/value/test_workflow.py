from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.value import workflow


@contextmanager
def _dummy_timed_workflow(_logger, _name):
    yield


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    default_input = tmp_path / "trade_sync_input.parquet"
    output_dir = tmp_path / "value_output"

    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401", min_year=2022, max_year=2024),
        method=SimpleNamespace(reference_year=2024, preserve_nominal_values=True),
        input_path=lambda: default_input,
        output_dir=lambda: output_dir,
        deflator_source_path=lambda: tmp_path / "deflator_source.csv",
        deflator_prepared_path=lambda: tmp_path / "deflator_prepared.parquet",
        enabled_products=lambda: {
            "deflated_trade": True,
            "audit": True,
            "decision_report": True,
        },
    )


def _patch_value_workflow(monkeypatch: pytest.MonkeyPatch, files: dict[str, Path], *, ready: bool) -> None:
    monkeypatch.setattr(workflow, "run_step", lambda logger, step_number, total_steps, title, runner: runner())
    monkeypatch.setattr(workflow, "require_artifact", lambda result, path_key, consumer_step, producer_product: result[path_key])
    monkeypatch.setattr(workflow, "require_result_path", lambda result, message, *keys: result[keys[0]])
    monkeypatch.setattr(workflow, "require_enabled_products", lambda workflow_name, enabled_products, required_products: None)
    monkeypatch.setattr(workflow, "require_product_dependency", lambda workflow_name, enabled_products, product, required_product: None)
    monkeypatch.setattr(workflow, "timed_workflow", _dummy_timed_workflow)
    monkeypatch.setattr(workflow, "separator", lambda logger: None)
    monkeypatch.setattr(workflow, "get_symbols", lambda _name: "OK")

    monkeypatch.setattr(
        workflow,
        "prepare_us_gdp_deflator",
        lambda cfg, run_id, force, logger: {"prepared_deflator_path": files["deflator"]},
    )
    monkeypatch.setattr(
        workflow,
        "deflate_trade_values",
        lambda cfg, input_path, deflator_path, run_id, force, logger: {
            "deflated_trade_path": files["deflated"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "run_value_output_audit",
        lambda cfg, input_path, deflated_trade_path, deflator_path, run_id, logger: {
            "audit_path": files["audit"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_value_report",
        lambda cfg, input_path, deflated_trade_path, deflator_path, audit_path, run_id, force, logger: {
            "report_path": files["report"],
            "latest_report_path": files["report"],
            "ready_for_validation": ready,
            "decision": "pass",
            "n_failed_audit_rows": 0,
        },
    )


def test_run_value_workflow_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    with pytest.raises(FileNotFoundError, match="Value input parquet not found"):
        workflow.run_value_workflow(
            cfg=cfg,
            run_id="run-value-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_value_workflow_happy_path_returns_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    explicit_input = tmp_path / "explicit_input.parquet"
    explicit_input.write_text("x", encoding="utf-8")

    files = {
        "deflator": tmp_path / "prepared_deflator.parquet",
        "deflated": tmp_path / "deflated_trade.parquet",
        "audit": tmp_path / "value_audit.csv",
        "report": tmp_path / "value_report.md",
    }
    for path in files.values():
        path.write_text("artifact", encoding="utf-8")

    _patch_value_workflow(monkeypatch, files, ready=True)

    result = workflow.run_value_workflow(
        cfg=cfg,
        run_id="run-value-2",
        input_path=explicit_input,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["ready_for_validation"] is True
    assert result["output_path"] == files["deflated"]
    assert result["report_path"] == files["report"]
    assert result["decision"] == "pass"


def test_run_value_workflow_raises_when_not_ready_for_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    explicit_input = tmp_path / "explicit_input.parquet"
    explicit_input.write_text("x", encoding="utf-8")

    files = {
        "deflator": tmp_path / "prepared_deflator.parquet",
        "deflated": tmp_path / "deflated_trade.parquet",
        "audit": tmp_path / "value_audit.csv",
        "report": tmp_path / "value_report.md",
    }
    for path in files.values():
        path.write_text("artifact", encoding="utf-8")

    _patch_value_workflow(monkeypatch, files, ready=False)

    with pytest.raises(RuntimeError, match="validation-ready output"):
        workflow.run_value_workflow(
            cfg=cfg,
            run_id="run-value-3",
            input_path=explicit_input,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )