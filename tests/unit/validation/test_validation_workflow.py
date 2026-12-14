from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from vacoda.steps.validation import workflow


@contextmanager
def _dummy_timed_workflow(_logger, _name):
    yield


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401", min_year=2022, max_year=2024),
        value_model=SimpleNamespace(enabled=True),
        input_path=lambda: tmp_path / "value_output.parquet",
        output_dir=lambda: tmp_path / "validation_output",
        enabled_products=lambda: {
            "prepared_input": True,
            "structural_audit": True,
            "training_sample": True,
            "model_predictions": True,
            "selected_model": True,
            "fitted_model": True,
            "value_selected_model": True,
            "value_fitted_model": True,
            "inference": True,
            "inference_audit": True,
            "quantity_plausibility": True,
            "release_readiness": True,
            "diagnostics": True,
            "decision_report": True,
        },
    )


def _patch_validation_workflow(monkeypatch: pytest.MonkeyPatch, files: dict[str, Path], *, primary_model_type: str = "ridge", ready_for_release: bool = True) -> None:
    monkeypatch.setattr(workflow, "run_step", lambda logger, step_number, total_steps, title, runner: runner())
    monkeypatch.setattr(workflow, "require_artifact", lambda result, path_key, consumer_step, producer_product: result[path_key])
    monkeypatch.setattr(workflow, "require_enabled_products", lambda workflow_name, enabled_products, required_products: None)
    monkeypatch.setattr(workflow, "timed_workflow", _dummy_timed_workflow)
    monkeypatch.setattr(workflow, "separator", lambda logger: None)
    monkeypatch.setattr(workflow, "replace", lambda cfg, model: cfg)

    monkeypatch.setattr(workflow, "prepare_validation_input", lambda cfg, input_path, run_id, force, logger: {"prepared_input_path": files["prepared"]})
    monkeypatch.setattr(workflow, "audit_structural_integrity", lambda cfg, input_path, run_id, force, logger: {"structural_audit_path": files["structural_audit"], "audit_passed": True})
    monkeypatch.setattr(workflow, "build_training_sample", lambda cfg, input_path, run_id, force, logger: {"training_sample_path": files["training_sample"]})
    monkeypatch.setattr(workflow, "train_validation_models", lambda cfg, input_path, run_id, force, logger: {"model_predictions_path": files["model_predictions"]})
    monkeypatch.setattr(
        workflow,
        "select_validation_model",
        lambda cfg, model_predictions_path, run_id, force, logger: {
            "selected_model_path": files["selected_model"],
            "selected_fallback_model_path": files["selected_fallback_model"],
        },
    )

    def fit_selected_validation_model_stub(cfg, training_sample_path, selected_model_path, run_id, force, logger, role="primary"):
        if role == "fallback":
            return {
                "fitted_model_path": files["fallback_fitted_model"],
                "model_bundle_path": files["fallback_model_bundle"],
                "history_path": files["fallback_history"],
                "model_name": "fallback_model",
                "model_type": "ridge",
            }
        return {
            "fitted_model_path": files["fitted_model"],
            "model_bundle_path": files["model_bundle"],
            "history_path": files["history"],
            "model_name": "primary_model",
            "model_type": primary_model_type,
        }

    monkeypatch.setattr(workflow, "fit_selected_validation_model", fit_selected_validation_model_stub)

    monkeypatch.setattr(
        workflow,
        "compare_and_select_value_model",
        lambda cfg, training_sample_path, selected_model_path, force, logger: {
            "value_selected_model_path": files["value_selected_model"],
            "value_model_predictions_path": files["value_model_predictions"],
        },
    )
    monkeypatch.setattr(
        workflow,
        "run_validation_inference",
        lambda **_: {"inference_path": files["inference"]},
    )
    monkeypatch.setattr(
        workflow,
        "audit_validation_inference",
        lambda **_: {
            "inference_audit_path": files["inference_audit"],
            "audit_passed": True,
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_plausibility",
        lambda **_: {
            "plausibility_path": files["plausibility"],
            "value_calibration_path": files["value_calibration"],
        },
    )
    monkeypatch.setattr(
        workflow,
        "evaluate_release_readiness",
        lambda **_: {
            "release_readiness_path": files["release_readiness"],
            "ready_for_release": ready_for_release,
            "failure_reasons": [] if ready_for_release else ["low_coverage"],
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_diagnostics",
        lambda **_: {
            "diagnostics_path": files["diagnostics"],
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_validation_report",
        lambda **_: {
            "report_path": files["report"],
            "latest_report_path": files["report_latest"],
        },
    )


def _artifact_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "prepared": tmp_path / "prepared.parquet",
        "structural_audit": tmp_path / "structural_audit.parquet",
        "training_sample": tmp_path / "training_sample.parquet",
        "model_predictions": tmp_path / "model_predictions.parquet",
        "selected_model": tmp_path / "selected_model.parquet",
        "selected_fallback_model": tmp_path / "selected_fallback_model.parquet",
        "fitted_model": tmp_path / "fitted_model.pkl",
        "model_bundle": tmp_path / "model_bundle.pkl",
        "history": tmp_path / "history.parquet",
        "fallback_fitted_model": tmp_path / "fallback_fitted_model.pkl",
        "fallback_model_bundle": tmp_path / "fallback_model_bundle.pkl",
        "fallback_history": tmp_path / "fallback_history.parquet",
        "value_selected_model": tmp_path / "value_selected_model.parquet",
        "value_model_predictions": tmp_path / "value_model_predictions.parquet",
        "inference": tmp_path / "inference.parquet",
        "inference_audit": tmp_path / "inference_audit.parquet",
        "plausibility": tmp_path / "plausibility.parquet",
        "value_calibration": tmp_path / "value_calibration.parquet",
        "release_readiness": tmp_path / "release_readiness.parquet",
        "diagnostics": tmp_path / "diagnostics.parquet",
        "report": tmp_path / "validation_report.md",
        "report_latest": tmp_path / "validation_report_latest.md",
    }


def test_run_validation_workflow_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)

    with pytest.raises(FileNotFoundError, match="Validation input parquet not found"):
        workflow.run_validation_workflow(
            cfg=cfg,
            run_id="run-validation-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_validation_workflow_rejects_missing_value_model_when_enabled(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.value_model = None
    cfg.input_path().write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="requires validation.value_model"):
        workflow.run_validation_workflow(
            cfg=cfg,
            run_id="run-validation-2",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_run_validation_workflow_happy_path_returns_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.input_path().write_text("x", encoding="utf-8")

    files = _artifact_paths(tmp_path)
    _patch_validation_workflow(monkeypatch, files, primary_model_type="ridge", ready_for_release=True)

    result = workflow.run_validation_workflow(
        cfg=cfg,
        run_id="run-validation-3",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["ready_for_release"] is True
    assert result["inference_path"] == files["inference"]
    assert result["report_path"] == files["report"]
    assert result["selected_fallback_model_path"] is None
    assert result["fallback_fitted_model_path"] is None


def test_run_validation_workflow_fallback_branch_sets_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.input_path().write_text("x", encoding="utf-8")

    files = _artifact_paths(tmp_path)
    _patch_validation_workflow(monkeypatch, files, primary_model_type="embedding_mlp", ready_for_release=False)

    result = workflow.run_validation_workflow(
        cfg=cfg,
        run_id="run-validation-4",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None),
    )

    assert result["ready_for_release"] is False
    assert result["selected_fallback_model_path"] == files["selected_fallback_model"]
    assert result["fallback_fitted_model_path"] == files["fallback_fitted_model"]
    assert result["fallback_model_bundle_path"] == files["fallback_model_bundle"]
    assert result["release_failure_reasons"] == ["low_coverage"]


def test_run_validation_workflow_raises_when_value_selection_missing_predictions_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.input_path().write_text("x", encoding="utf-8")

    files = _artifact_paths(tmp_path)
    _patch_validation_workflow(monkeypatch, files, primary_model_type="ridge", ready_for_release=True)

    monkeypatch.setattr(
        workflow,
        "compare_and_select_value_model",
        lambda cfg, training_sample_path, selected_model_path, force, logger: {
            "value_selected_model_path": files["value_selected_model"],
            # Missing value_model_predictions_path on purpose
        },
    )

    with pytest.raises(KeyError):
        workflow.run_validation_workflow(
            cfg=cfg,
            run_id="run-validation-deps-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None),
        )


def test_run_validation_workflow_disabled_value_selection_does_not_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.input_path().write_text("x", encoding="utf-8")

    cfg.enabled_products = lambda: {
        "prepared_input": True,
        "structural_audit": True,
        "training_sample": True,
        "model_predictions": True,
        "selected_model": True,
        "fitted_model": True,
        "value_selected_model": False,
        "value_fitted_model": False,
        "inference": True,
        "inference_audit": True,
        "quantity_plausibility": True,
        "release_readiness": True,
        "diagnostics": True,
        "decision_report": True,
    }

    files = _artifact_paths(tmp_path)
    _patch_validation_workflow(monkeypatch, files, primary_model_type="ridge", ready_for_release=True)

    result = workflow.run_validation_workflow(
        cfg=cfg,
        run_id="run-validation-deps-2",
        logger=SimpleNamespace(info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None),
    )

    assert result["status"] == "completed"
    assert result["inference_path"] == files["inference"]


def _synthetic_validation_workflow_unit_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.input_path().write_text("synthetic value output", encoding="utf-8")

    files = _artifact_paths(tmp_path)
    calls: list[tuple[int, str]] = []

    def run_step_stub(*, logger, step_number, total_steps, title, runner):
        assert total_steps == workflow.TOTAL_WORKFLOW_STEPS
        assert workflow.TOTAL_WORKFLOW_STEPS == 15
        calls.append((step_number, title))
        return runner()

    monkeypatch.setattr(workflow, "run_step", run_step_stub)
    monkeypatch.setattr(workflow, "require_artifact", lambda result, path_key, consumer_step, producer_product: result[path_key])
    monkeypatch.setattr(workflow, "require_enabled_products", lambda workflow_name, enabled_products, required_products: None)
    monkeypatch.setattr(workflow, "timed_workflow", _dummy_timed_workflow)
    monkeypatch.setattr(workflow, "separator", lambda logger: None)
    monkeypatch.setattr(workflow, "replace", lambda cfg, model: cfg)

    monkeypatch.setattr(
        workflow,
        "prepare_validation_input",
        lambda cfg, input_path, run_id, force, logger: {"prepared_input_path": files["prepared"]},
    )
    monkeypatch.setattr(
        workflow,
        "audit_structural_integrity",
        lambda cfg, input_path, run_id, force, logger: {
            "structural_audit_path": files["structural_audit"],
            "audit_passed": True,
        },
    )
    monkeypatch.setattr(
        workflow,
        "build_training_sample",
        lambda cfg, input_path, run_id, force, logger: {"training_sample_path": files["training_sample"]},
    )
    monkeypatch.setattr(
        workflow,
        "train_validation_models",
        lambda cfg, input_path, run_id, force, logger: {"model_predictions_path": files["model_predictions"]},
    )

    def select_model_stub(*, cfg, model_predictions_path, run_id, force, logger):
        assert model_predictions_path == files["model_predictions"]
        return {
            "selected_model_path": files["selected_model"],
            "selected_fallback_model_path": files["selected_fallback_model"],
        }

    monkeypatch.setattr(workflow, "select_validation_model", select_model_stub)

    def fit_model_stub(*, cfg, training_sample_path, selected_model_path, run_id, force, logger, role="primary"):
        assert training_sample_path == files["training_sample"]
        if role == "fallback":
            assert selected_model_path == files["selected_fallback_model"]
            return {
                "fitted_model_path": files["fallback_fitted_model"],
                "model_bundle_path": files["fallback_model_bundle"],
                "model_name": "ridge_fallback",
                "model_type": "ridge",
            }
        assert selected_model_path == files["selected_model"]
        return {
            "fitted_model_path": files["fitted_model"],
            "model_bundle_path": files["model_bundle"],
            "model_name": "embedding_primary",
            "model_type": "embedding_mlp",
        }

    monkeypatch.setattr(workflow, "fit_selected_validation_model", fit_model_stub)

    def compare_value_stub(*, cfg, training_sample_path, selected_model_path, force, logger):
        assert training_sample_path == files["training_sample"]
        assert selected_model_path == files["selected_model"]
        return {
            "value_selected_model_path": files["value_selected_model"],
            "value_model_predictions_path": files["value_model_predictions"],
        }

    monkeypatch.setattr(workflow, "compare_and_select_value_model", compare_value_stub)

    def inference_stub(**kwargs):
        assert kwargs["input_path"] == files["training_sample"]
        assert kwargs["fitted_model_path"] == files["fitted_model"]
        assert kwargs["model_bundle_path"] == files["model_bundle"]
        assert kwargs["fallback_fitted_model_path"] == files["fallback_fitted_model"]
        assert kwargs["value_fitted_model_path"] is not None
        return {"inference_path": files["inference"]}

    monkeypatch.setattr(workflow, "run_validation_inference", inference_stub)

    monkeypatch.setattr(
        workflow,
        "audit_validation_inference",
        lambda **kwargs: {
            "inference_audit_path": files["inference_audit"],
            "audit_passed": True,
        },
    )

    def plausibility_stub(**kwargs):
        assert kwargs["inference_path"] == files["inference"]
        assert kwargs["value_selection_predictions_path"] == files["value_model_predictions"]
        return {
            "plausibility_path": files["plausibility"],
            "value_calibration_path": files["value_calibration"],
        }

    monkeypatch.setattr(workflow, "build_plausibility", plausibility_stub)

    def release_stub(**kwargs):
        assert kwargs["value_calibration_path"] == files["value_calibration"]
        assert kwargs["deviation_score_path"] == files["plausibility"]
        return {
            "release_readiness_path": files["release_readiness"],
            "ready_for_release": True,
            "failure_reasons": [],
        }

    monkeypatch.setattr(workflow, "evaluate_release_readiness", release_stub)

    def diagnostics_stub(**kwargs):
        assert kwargs["model_predictions_path"] == files["model_predictions"]
        assert kwargs["value_model_predictions_path"] == files["value_model_predictions"]
        assert kwargs["inference_path"] == files["inference"]
        return {"diagnostics_path": files["diagnostics"]}

    monkeypatch.setattr(workflow, "build_diagnostics", diagnostics_stub)

    def report_stub(**kwargs):
        assert kwargs["prepared_input_path"] == files["prepared"]
        assert kwargs["diagnostics_path"] == files["diagnostics"]
        assert kwargs["inference_path"] == files["inference"]
        return {
            "report_path": files["report"],
            "latest_report_path": files["report_latest"],
        }

    monkeypatch.setattr(workflow, "build_validation_report", report_stub)

    result = workflow.run_validation_workflow(
        cfg=cfg,
        run_id="run-synthetic-validation-e2e",
        force=True,
        logger=SimpleNamespace(info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None),
    )

    assert [step_number for step_number, _ in calls] == list(range(1, 16))
    assert [title for _, title in calls] == workflow.WORKFLOW_STEPS
    assert result["status"] == "completed"
    assert result["ready_for_release"] is True
    assert result["prepared_input_path"] == files["prepared"]
    assert result["structural_audit_path"] == files["structural_audit"]
    assert result["inference_path"] == files["inference"]
    assert result["inference_audit_path"] == files["inference_audit"]
    assert result["diagnostics_path"] == files["diagnostics"]
    assert result["report_path"] == files["report"]
    assert result["selected_fallback_model_path"] == files["selected_fallback_model"]
    assert result["fallback_fitted_model_path"] == files["fallback_fitted_model"]