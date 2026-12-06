from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.trade_sync import workflow


@contextmanager
def _dummy_timed_workflow(_logger, _name):
    yield


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    default_input = tmp_path / "cif_fob_corrected.parquet"

    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401", min_year=2022, max_year=2024),
        method=SimpleNamespace(
            reconciliation=SimpleNamespace(
                method="reliability_weighted",
                retain_unmatched_flows=True,
            )
        ),
        diagnostics=SimpleNamespace(
            agreement_tolerance=SimpleNamespace(enabled=True)
        ),
        input_path=lambda: default_input,
        output_dir=lambda: tmp_path / "trade_sync_output",
        enabled_products=lambda: {
            "prepared_input": True,
            "bilateral_pairs": True,
            "reliability_evidence": True,
            "country_reliability": True,
            "reconciled_trade": True,
            "reconciliation_audit": True,
            "reconciled_quantity": True,
            "reconciliation_audit_quantity": True,
            "diagnostics": True,
            "decision_report": True,
        },
    )


def _patch_orchestration(monkeypatch: pytest.MonkeyPatch, files: dict[str, Path]) -> None:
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
        "prepare_trade_sync_input",
        lambda cfg, input_path, run_id, force, logger: {"prepared_input_path": files["prepared"]},
    )
    monkeypatch.setattr(
        workflow,
        "build_trade_sync_pairs",
        lambda cfg, input_path, run_id, force, logger: {"bilateral_pairs_path": files["pairs"]},
    )
    monkeypatch.setattr(
        workflow,
        "build_trade_sync_reliability_evidence",
        lambda cfg, input_path, run_id, force, logger: {"reliability_evidence_path": files["evidence"]},
    )
    monkeypatch.setattr(
        workflow,
        "estimate_trade_sync_country_reliability",
        lambda cfg, input_path, run_id, force, logger: {"country_reliability_path": files["country_reliability"]},
    )
    monkeypatch.setattr(
        workflow,
        "reconcile_trade",
        lambda cfg, prepared_input_path, reliability_evidence_path, country_reliability_path, run_id, force, logger: {
            "reconciled_trade_path": files["reconciled_trade"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "audit_trade_reconciliation",
        lambda cfg, prepared_input_path, reconciled_trade_path, run_id, force, logger: {
            "reconciliation_audit_path": files["trade_audit"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "reconcile_bilateral_quantity",
        lambda cfg, reconciled_trade_path, run_id, force, logger: {
            "reconciled_quantity_path": files["reconciled_quantity"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "audit_quantity_reconciliation",
        lambda cfg, reconciled_trade_path, reconciled_quantity_path, run_id, force, logger: {
            "quantity_reconciliation_audit_path": files["quantity_audit"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_trade_sync_diagnostics",
        lambda cfg, reconciled_trade_path, country_reliability_path, reconciliation_audit_path, quantity_reconciliation_audit_path, run_id, force, logger: {
            "diagnostics_path": files["diagnostics"]
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_trade_sync_report",
        lambda cfg, reconciled_trade_path, country_reliability_path, reconciliation_audit_path, quantity_reconciliation_audit_path, diagnostics_path, run_id, force, logger: {
            "report_path": files["report"],
            "latest_report_path": files["report"],
            "decision": "pass",
        },
    )


def test_run_trade_sync_workflow_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    with pytest.raises(FileNotFoundError, match="Trade Sync input parquet not found"):
        workflow.run_trade_sync_workflow(
            cfg=cfg,
            run_id="run-ts-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_trade_sync_workflow_happy_path_returns_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    explicit_input = tmp_path / "explicit_input.parquet"
    explicit_input.write_text("x", encoding="utf-8")

    files = {
        "prepared": tmp_path / "prepared.parquet",
        "pairs": tmp_path / "pairs.parquet",
        "evidence": tmp_path / "evidence.parquet",
        "country_reliability": tmp_path / "country_reliability.parquet",
        "reconciled_trade": tmp_path / "reconciled_trade.parquet",
        "trade_audit": tmp_path / "trade_audit.parquet",
        "reconciled_quantity": tmp_path / "reconciled_quantity.parquet",
        "quantity_audit": tmp_path / "quantity_audit.parquet",
        "diagnostics": tmp_path / "diagnostics.parquet",
        "report": tmp_path / "report.md",
    }

    for path in files.values():
        path.write_text("artifact", encoding="utf-8")

    _patch_orchestration(monkeypatch, files)

    result = workflow.run_trade_sync_workflow(
        cfg=cfg,
        run_id="run-ts-2",
        input_path=explicit_input,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["ready_for_value_sync"] is True
    assert result["output_path"] == files["reconciled_quantity"]
    assert result["reconciled_trade_path"] == files["reconciled_trade"]
    assert result["report_path"] == files["report"]
    assert result["decision"] == "pass"


def test_run_trade_sync_workflow_raises_when_output_not_usable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    explicit_input = tmp_path / "explicit_input.parquet"
    explicit_input.write_text("x", encoding="utf-8")

    files = {
        "prepared": tmp_path / "prepared.parquet",
        "pairs": tmp_path / "pairs.parquet",
        "evidence": tmp_path / "evidence.parquet",
        "country_reliability": tmp_path / "country_reliability.parquet",
        "reconciled_trade": tmp_path / "reconciled_trade.parquet",
        "trade_audit": tmp_path / "trade_audit.parquet",
        "reconciled_quantity": tmp_path / "missing_reconciled_quantity.parquet",
        "quantity_audit": tmp_path / "quantity_audit.parquet",
        "diagnostics": tmp_path / "diagnostics.parquet",
        "report": tmp_path / "report.md",
    }

    for key, path in files.items():
        if key == "reconciled_quantity":
            continue
        path.write_text("artifact", encoding="utf-8")

    _patch_orchestration(monkeypatch, files)

    with pytest.raises(RuntimeError, match="usable reconciled-trade output"):
        workflow.run_trade_sync_workflow(
            cfg=cfg,
            run_id="run-ts-3",
            input_path=explicit_input,
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )
