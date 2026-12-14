from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.quantity import workflow


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    out_dir = tmp_path / "quantity_output"
    default_input = tmp_path / "default_input.parquet"

    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401", min_year=2022, max_year=2024),
        method=SimpleNamespace(
            kg_reconciliation=SimpleNamespace(
                quantity_unit="kg",
                require_positive_values=True,
                source_selection=SimpleNamespace(method="priority"),
                agreement=SimpleNamespace(relative_tolerance=0.05),
            ),
            gross_weight=SimpleNamespace(use_as_quantity_proxy=False),
        ),
        input_path=lambda: default_input,
        output_dir=lambda: out_dir,
        enabled_products=lambda: {
            "prepared_input": True,
            "reconciliation_evidence": True,
            "synchronized_quantity": True,
            "imputed_quantity": True,
            "diagnostics": True,
            "decision_report": True,
        },
    )


@contextmanager
def _dummy_timed_workflow(_logger, _name):
    yield


def _patch_orchestration(monkeypatch: pytest.MonkeyPatch, files: dict[str, Path], *, ready: bool = True) -> None:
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
        "prepare_quantity_input",
        lambda cfg, input_path, run_id, force, logger: {"prepared_input_path": files["prepared"]},
    )
    monkeypatch.setattr(
        workflow,
        "build_quantity_reconciliation_evidence",
        lambda cfg, input_path, run_id, force, logger: {
            "reconciliation_evidence_path": files["evidence"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "synchronize_quantity",
        lambda cfg, prepared_input_path, reconciliation_evidence_path, run_id, force, logger: {
            "synchronized_quantity_path": files["synchronized"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "impute_missing_quantities",
        lambda cfg, synchronized_quantity_path, run_id, logger: {
            "imputed_quantity_path": files["imputed"],
            "audit_passed": ready,
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_quantity_diagnostics",
        lambda cfg, prepared_input_path, reconciliation_evidence_path, synchronized_quantity_path, imputed_quantity_path, run_id, force, logger: {
            "diagnostics_path": files["diagnostics"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "run_quantity_output_audit",
        lambda cfg, synchronized_quantity_path, run_id, logger: {
            "audit_path": files["audit"],
            "audit_passed": ready,
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_quantity_report",
        lambda cfg, prepared_input_path, reconciliation_evidence_path, synchronized_quantity_path, imputed_quantity_path, diagnostics_path, run_id, force, logger: {
            "report_path": files["report"],
            "latest_report_path": files["report"],
            "decision": "approved",
        },
    )


def test_run_quantity_workflow_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    with pytest.raises(FileNotFoundError, match="Quantity input parquet not found"):
        workflow.run_quantity_workflow(
            cfg=cfg,
            run_id="run-quantity-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_quantity_workflow_happy_path_returns_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    explicit_input = tmp_path / "explicit_input.parquet"
    explicit_input.write_text("x", encoding="utf-8")

    files = {
        "prepared": tmp_path / "prepared.parquet",
        "evidence": tmp_path / "evidence.parquet",
        "synchronized": tmp_path / "synchronized.parquet",
        "imputed": tmp_path / "imputed.parquet",
        "diagnostics": tmp_path / "diagnostics.parquet",
        "audit": tmp_path / "audit.parquet",
        "report": tmp_path / "decision_report.md",
    }

    for path in files.values():
        path.write_text("artifact", encoding="utf-8")

    _patch_orchestration(monkeypatch, files, ready=True)

    result = workflow.run_quantity_workflow(
        cfg=cfg,
        run_id="run-quantity-2",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        input_path=explicit_input,
    )

    assert result["status"] == "completed"
    assert result["ready_for_cif_fob"] is True
    assert result["imputed_quantity_path"] == files["imputed"]
    assert result["report_path"] == files["report"]
    assert result["decision"] == "approved"


def test_run_quantity_workflow_raises_when_handoff_not_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    explicit_input = tmp_path / "explicit_input.parquet"
    explicit_input.write_text("x", encoding="utf-8")

    files = {
        "prepared": tmp_path / "prepared.parquet",
        "evidence": tmp_path / "evidence.parquet",
        "synchronized": tmp_path / "synchronized.parquet",
        "imputed": tmp_path / "imputed.parquet",
        "diagnostics": tmp_path / "diagnostics.parquet",
        "audit": tmp_path / "audit.parquet",
        "report": tmp_path / "decision_report.md",
    }

    for path in files.values():
        path.write_text("artifact", encoding="utf-8")

    _patch_orchestration(monkeypatch, files, ready=False)

    with pytest.raises(RuntimeError, match="handoff failed"):
        workflow.run_quantity_workflow(
            cfg=cfg,
            run_id="run-quantity-3",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
            input_path=explicit_input,
        )