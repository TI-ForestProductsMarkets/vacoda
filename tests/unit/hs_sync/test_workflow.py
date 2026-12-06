from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from vacoda.steps.hs_sync import workflow


@contextmanager
def _dummy_timed_workflow(_logger, _name):
    yield


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    input_dir = tmp_path / "coverage_input"
    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="H5", min_year=2020, max_year=2024),
        coverage=SimpleNamespace(input=SimpleNamespace(pattern="*.csv")),
        coverage_input_dir=lambda: input_dir,
        workflow_enabled_products=lambda: {
            "coverage": True,
            "equal_split_allocation": True,
            "complete_mapping_weights": True,
            "hs_sync_apply": True,
        },
        decision_report_path=lambda run_id: tmp_path / f"hs_sync_report_{run_id}.md",
        decision_report_latest_path=lambda: tmp_path / "hs_sync_report_latest.md",
    )


def _patch_workflow(monkeypatch: pytest.MonkeyPatch, files: dict[str, Path], *, ready: bool) -> None:
    monkeypatch.setattr(workflow, "timed_workflow", _dummy_timed_workflow)
    monkeypatch.setattr(workflow, "run_step", lambda logger, step_number, total_steps, title, runner: runner())
    monkeypatch.setattr(workflow, "require_enabled_products", lambda workflow_name, enabled_products, required_products: None)
    monkeypatch.setattr(workflow, "require_artifact", lambda result, path_key, consumer_step, producer_product: result[path_key])

    monkeypatch.setattr(workflow, "run_comtrade_mapping_preparation", lambda cfg, run_id, force, logger: {"status": "completed"})
    monkeypatch.setattr(
        workflow,
        "load_target_hs_coverage_inputs",
        lambda cfg, logger: {
            "input_dir": files["input_dir"],
            "mapping_dir": files["mapping_dir"],
            "output_dir": files["coverage_output_dir"],
            "source_summary": pd.DataFrame([{"x": 1}]),
            "mappings": {"H2_to_H5": pd.DataFrame([{"y": 1}])},
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_target_hs_coverage_products",
        lambda cfg, input_dir, source_summary, mappings, logger: {
            "mapping_coverage": pd.DataFrame([{"a": 1}]),
            "source_code_coverage": pd.DataFrame([{"b": 2}]),
        },
    )
    monkeypatch.setattr(
        workflow,
        "write_target_hs_coverage_outputs",
        lambda cfg, tables, run_id, logger: {"status": "completed"},
    )
    monkeypatch.setattr(
        workflow,
        "run_comtrade_mapping_audit",
        lambda cfg, run_id, logger, expect_no_missing, fail_on_error: {"status": "completed"},
    )
    monkeypatch.setattr(
        workflow,
        "run_equal_split_allocation",
        lambda cfg, run_id, force, logger: {"status": "completed"},
    )
    monkeypatch.setattr(
        workflow,
        "run_complete_mapping_weights",
        lambda cfg, run_id, force, logger: {"status": "completed"},
    )
    monkeypatch.setattr(
        workflow,
        "run_hs_sync_apply",
        lambda cfg, run_id, force, logger: {"status": "completed", "output_path": files["applied_parquet"]},
    )
    monkeypatch.setattr(
        workflow,
        "run_hs_sync_applied_output_audit",
        lambda cfg, run_id, logger: {
            "status": "completed",
            "audit_path": files["applied_audit"],
            "ready_for_quantity": ready,
            "n_failed_audit_rows": 0 if ready else 3,
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_hs_sync_report",
        lambda **_: {
            "report_path": files["report"],
            "latest_report_path": files["report_latest"],
        },
    )


def test_load_coverage_inputs_step_returns_expected_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_inputs = {
        "input_dir": Path("/tmp/input"),
        "mapping_dir": Path("/tmp/mapping"),
        "output_dir": Path("/tmp/output"),
        "source_summary": pd.DataFrame([{"k": 1}]),
        "mappings": {"H2_to_H5": pd.DataFrame([{"v": 1}])},
    }
    monkeypatch.setattr(workflow, "load_target_hs_coverage_inputs", lambda cfg, logger: fake_inputs)

    result = workflow.load_coverage_inputs_step(
        cfg=SimpleNamespace(),
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["coverage_inputs"] is fake_inputs
    assert result["input_dir"] == fake_inputs["input_dir"]


def test_build_coverage_tables_step_reports_table_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = {
        "mapping_coverage": pd.DataFrame([[1, 2]]),
        "source_code_coverage": pd.DataFrame([[3, 4], [5, 6]]),
    }
    monkeypatch.setattr(
        workflow,
        "build_target_hs_coverage_products",
        lambda cfg, input_dir, source_summary, mappings, logger: tables,
    )

    result = workflow.build_coverage_tables_step(
        cfg=SimpleNamespace(),
        coverage_inputs={
            "input_dir": Path("/tmp/input"),
            "source_summary": pd.DataFrame([{"x": 1}]),
            "mappings": {"H2_to_H5": pd.DataFrame([{"y": 1}])},
        },
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["coverage_tables"] is tables
    assert result["table_shapes"]["mapping_coverage"] == (1, 2)
    assert result["table_shapes"]["source_code_coverage"] == (2, 2)


def test_run_hs_sync_workflow_raises_when_input_dir_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    with pytest.raises(FileNotFoundError, match="input directory not found"):
        workflow.run_hs_sync_workflow(
            cfg=cfg,
            run_id="run-hs-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_hs_sync_workflow_happy_path_returns_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    input_dir = cfg.coverage_input_dir()
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "sample.csv").write_text("x", encoding="utf-8")

    files = {
        "input_dir": input_dir,
        "mapping_dir": tmp_path / "mapping",
        "coverage_output_dir": tmp_path / "coverage_out",
        "applied_parquet": tmp_path / "hs_sync_applied.parquet",
        "applied_audit": tmp_path / "hs_sync_applied.audit.csv",
        "report": tmp_path / "hs_sync_report.md",
        "report_latest": tmp_path / "hs_sync_report_latest.md",
    }
    files["applied_parquet"].write_text("x", encoding="utf-8")
    files["applied_audit"].write_text("x", encoding="utf-8")
    files["report"].write_text("x", encoding="utf-8")
    files["report_latest"].write_text("x", encoding="utf-8")

    _patch_workflow(monkeypatch, files, ready=True)

    result = workflow.run_hs_sync_workflow(
        cfg=cfg,
        run_id="run-hs-2",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["ready_for_quantity"] is True
    assert result["output_path"] == files["applied_parquet"]
    assert result["audit_path"] == files["applied_audit"]
    assert result["report_path"] == files["report"]


def test_run_hs_sync_workflow_raises_when_not_ready_for_quantity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    input_dir = cfg.coverage_input_dir()
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "sample.csv").write_text("x", encoding="utf-8")

    files = {
        "input_dir": input_dir,
        "mapping_dir": tmp_path / "mapping",
        "coverage_output_dir": tmp_path / "coverage_out",
        "applied_parquet": tmp_path / "hs_sync_applied.parquet",
        "applied_audit": tmp_path / "hs_sync_applied.audit.csv",
        "report": tmp_path / "hs_sync_report.md",
        "report_latest": tmp_path / "hs_sync_report_latest.md",
    }
    files["report"].write_text("x", encoding="utf-8")

    _patch_workflow(monkeypatch, files, ready=False)

    with pytest.raises(RuntimeError, match="did not approve"):
        workflow.run_hs_sync_workflow(
            cfg=cfg,
            run_id="run-hs-3",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )