from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.cif_fob import workflow


@contextmanager
def _dummy_timed_workflow(_logger, _name):
    yield


def _patch_workflow_happy_path(
    monkeypatch: pytest.MonkeyPatch,
    *,
    imputed_trade_path: Path,
    imputation_audit_path: Path,
    ready_for_trade_sync: bool,
) -> None:
    monkeypatch.setattr(workflow, "timed_workflow", _dummy_timed_workflow)
    monkeypatch.setattr(workflow, "run_step", lambda logger, step_number, total_steps, title, runner: runner())
    monkeypatch.setattr(workflow, "require_enabled_products", lambda workflow_name, enabled_products, required_products: None)
    monkeypatch.setattr(workflow, "require_product_dependency", lambda workflow_name, enabled_products, product, required_product: None)
    monkeypatch.setattr(
        workflow,
        "require_artifact",
        lambda result, path_key, consumer_step, producer_product: result[path_key],
    )
    monkeypatch.setattr(workflow, "get_symbols", lambda _name: "INFO")

    monkeypatch.setattr(
        workflow,
        "prepare_cif_fob_input",
        lambda cfg, run_id, force, logger: {"prepared_input_path": cfg.product_path("prepared_input")},
    )
    monkeypatch.setattr(
        workflow,
        "build_mirror_pairs",
        lambda cfg, input_path, run_id, force, logger: {"mirror_pairs_path": cfg.product_path("mirror_pairs")},
    )
    monkeypatch.setattr(
        workflow,
        "build_training_sample",
        lambda cfg, input_path, run_id, force, logger: {"training_sample_path": cfg.product_path("training_sample")},
    )
    monkeypatch.setattr(
        workflow,
        "build_training_features",
        lambda cfg, input_path, run_id, force, logger: {"training_features_path": cfg.product_path("training_features")},
    )
    monkeypatch.setattr(
        workflow,
        "write_training_evidence_audit",
        lambda input_path, output_path, threads, logger: {
            "training_evidence_audit_path": output_path
        },
    )
    monkeypatch.setattr(
        workflow,
        "estimate_cif_fob_rates",
        lambda cfg, input_path, run_id, force, logger: {
            "estimated_rates_path": cfg.product_path("estimated_rates"),
            "maximum_factor": 2.0,
        },
    )
    monkeypatch.setattr(
        workflow,
        "apply_cif_fob_weights",
        lambda cfg, estimated_rates_path, force, logger: {
            "corrected_trade_path": cfg.product_path("corrected_trade"),
            "ready_for_trade_sync": True,
        },
    )
    monkeypatch.setattr(
        workflow,
        "impute_cif_fob_factors",
        lambda cfg, corrected_trade_path, estimated_rates_path, mirror_pairs_path, maximum_factor, run_id, force, logger: {
            "imputed_trade_path": imputed_trade_path,
            "imputation_audit_path": imputation_audit_path,
            "ready_for_trade_sync": ready_for_trade_sync,
        },
    )
    monkeypatch.setattr(
        workflow,
        "write_primary_holdout_diagnostics",
        lambda cfg, estimated_rates_path, force, logger: {
            "diagnostics_path": cfg.product_path("diagnostics"),
            "n_rows": 1,
            "year_min": 2022,
            "year_max": 2022,
            "median_ape": 0.1,
            "mean_ape": 0.1,
            "p90_ape": 0.1,
        },
    )
    monkeypatch.setattr(
        workflow,
        "write_cif_fob_decision_report",
        lambda **_: {
            "report_path": Path("/tmp/fake_report.md"),
            "latest_report_path": Path("/tmp/fake_report_latest.md"),
        },
    )


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    products = SimpleNamespace(
        prepared_input=SimpleNamespace(enable=True),
        mirror_pairs=SimpleNamespace(enable=True),
        training_sample=SimpleNamespace(enable=True),
        training_features=SimpleNamespace(enable=True),
        training_evidence_audit=SimpleNamespace(enable=True),
        estimated_rates=SimpleNamespace(enable=True),
        imputed_trade=SimpleNamespace(enable=True),
        diagnostics=SimpleNamespace(enable=True),
        corrected_trade=SimpleNamespace(enable=True),
    )
    artifacts = SimpleNamespace(enable=True)

    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401", min_year=2022, max_year=2024),
        engine=SimpleNamespace(threads=2),
        products=products,
        artifacts=artifacts,
        input_path=lambda: tmp_path / "input.parquet",
        output_dir=lambda: tmp_path / "output",
        product_path=lambda name: tmp_path / f"{name}.parquet",
    )


def test_get_enabled_products_reflects_configuration_flags() -> None:
    cfg = _make_cfg(Path("/tmp"))
    cfg.products.training_features.enable = False
    cfg.artifacts.enable = False

    enabled = workflow.get_enabled_products(cfg)

    assert enabled["prepared_input"] is True
    assert enabled["training_features"] is False
    assert enabled["decision_report"] is False


def test_run_cif_fob_workflow_raises_if_ready_but_parquet_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.input_path().write_text("x", encoding="utf-8")

    missing_parquet = tmp_path / "does_not_exist.parquet"
    existing_audit = tmp_path / "imputation_audit.csv"
    existing_audit.write_text("x", encoding="utf-8")

    _patch_workflow_happy_path(
        monkeypatch,
        imputed_trade_path=missing_parquet,
        imputation_audit_path=existing_audit,
        ready_for_trade_sync=True,
    )

    with pytest.raises(RuntimeError, match="Parquet does not exist"):
        workflow.run_cif_fob_workflow(
            cfg=cfg,
            run_id="run-cif-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )
