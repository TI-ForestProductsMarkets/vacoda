"""vacoda.steps.release.workflow

Orchestrate VACODA Release after Validation.

This module contains orchestration only. Candidate construction, audits,
publication, diagnostics, and reporting belong to their respective modules.

NOTE: The five imported Release step functions are interfaces to implement next.
This workflow cannot run until those modules exist and honor the contracts below.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from vacoda.config.steps.release import ReleaseConfig
from vacoda.config.steps.validation import ValidationConfig

from vacoda.utils.artifacts import require_artifact, require_enabled_products
from vacoda.utils.display import get_symbols
from vacoda.utils.runtime import run_step, separator, timed_workflow

from vacoda.steps.release.prepare_input import prepare_release_input
from vacoda.steps.release.build_release import build_release_candidates
from vacoda.steps.release.audit_release import audit_release_candidates
from vacoda.steps.release.publish import publish_release_datasets
from vacoda.steps.release.diagnostics import build_release_diagnostics
from vacoda.steps.release.reporting import build_release_report

REQUIRED_PRODUCTS = (
    "prepare_input",
    "release",
    "release_audit",
    "diagnostics",
)

WORKFLOW_STEPS = [
    "Prepare Input for Release",
    "Build Release datasets",
    "Audit Release datasets",
    "Publish Release datasets",
    "Build Release diagnostics",
    "Write Release decision report",
]

TOTAL_WORKFLOW_STEPS = len(WORKFLOW_STEPS)


def run_release_workflow(
    *,
    cfg: ReleaseConfig,
    validation_cfg: ValidationConfig,
    source_paths: dict[str, Path],
    prepared_input_path: Path,
    inference_input_path: Path,
    plausibility_input_path: Path,
    run_id: str,
    logger,
    force: bool = False,
) -> dict[str, Any]:
    """Release a validated canonical population as standard/enriched datasets.

    Pipeline callers should supply BOTH resolved Validation artifact paths.
    Standalone callers may omit prepared_input_path; to resolve inference
    independently, supply training_definition if inference_input_path is absent.

    """
    enabled_products = cfg.enabled_products()
    quantity_col = str(validation_cfg.model.target.column)
    if quantity_col not in cfg.schema.standard:
        raise ValueError(
            f"Release standard schema must include Validation target {quantity_col!r}."
        )
    require_enabled_products(
        workflow_name="Release",
        enabled_products=enabled_products,
        required_products=REQUIRED_PRODUCTS,
    )

    # Resolve and validate identity without creating a published directory.
    standard_path = cfg.product_path("release", release_id=run_id)
    enriched_path = cfg.enriched_path(release_id=run_id)
    staging_dir = cfg.output_dir() / ".staging" / run_id
    checkpoint_dir = standard_path.parent / "checkpoints"
    workflow_start = perf_counter()

    with timed_workflow(logger, "Release"):
        logger.info("Run ID: %s", run_id)
        logger.info("Release identity: %s", run_id)
        logger.info("Target HS: %s", cfg.scope.target_hs)
        logger.info("Year range: %s-%s", cfg.scope.min_year, cfg.scope.max_year)
        logger.info("Staging directory: %s", staging_dir)
        logger.info("Publication directory: %s", standard_path.parent)
        logger.info(
            "Enabled products: %s",
            " ".join(f"{name}={enabled}" for name, enabled in enabled_products.items()),
        )


        # ==================================================================
        # Step 1 — Prepare input for Release
        # ==================================================================
        prepare_result = run_step(
            logger=logger,
            step_number=1,
            total_steps=TOTAL_WORKFLOW_STEPS,
            title=WORKFLOW_STEPS[0],
             runner=lambda: prepare_release_input(
                    cfg=cfg,
                    validation_cfg=validation_cfg,
                    prepared_input_path=prepared_input_path,
                    inference_input_path=inference_input_path,
                    plausibility_input_path=plausibility_input_path,
                    run_id=run_id,
                    checkpoint_dir=checkpoint_dir,
                    logger=logger,
                ),
        )

        prepared_path = require_artifact(
            result=prepare_result,
            path_key="prepared_input_path",
            consumer_step=WORKFLOW_STEPS[1],
            producer_product="Validation Prepared input",
        )

        inference_path = require_artifact(
            result=prepare_result,
            path_key="inference_input_path",
            consumer_step=WORKFLOW_STEPS[1],
            producer_product="Validation Inference input",
        )

        plausibility_path = require_artifact(
            result=prepare_result,
            path_key="plausibility_input_path",
            consumer_step=WORKFLOW_STEPS[1],
            producer_product="Validation Plausibility input",
        )
        
        # ==================================================================
        # Step 2 — Build Release datasets
        # ==================================================================
        build_result = run_step(
            logger=logger,
            step_number=2,
            total_steps=TOTAL_WORKFLOW_STEPS,
            title=WORKFLOW_STEPS[1],
            runner=lambda: build_release_candidates(
                cfg=cfg,
                quantity_col=quantity_col,
                prepared_input_path=prepared_path,
                inference_input_path=inference_path,
                plausibility_input_path=plausibility_path,
                staging_dir=staging_dir,
                run_id=run_id,
                checkpoint_dir=checkpoint_dir,
                force=force,
                logger=logger,
            ),
        )
        candidate_standard_path = require_artifact(
            result=build_result,
            path_key="candidate_standard_path",
            consumer_step=WORKFLOW_STEPS[1],
            producer_product="standard Release candidate",
        )
        candidate_enriched_path = require_artifact(
            result=build_result,
            path_key="candidate_enriched_path",
            consumer_step=WORKFLOW_STEPS[1],
            producer_product="enriched Release candidate",
        )

        # ==================================================================
        # Step 3 — Audit candidates (must pass before publication)
        # ==================================================================
        audit_result = run_step(
            logger=logger,
            step_number=3,
            total_steps=TOTAL_WORKFLOW_STEPS,
            title=WORKFLOW_STEPS[2],
            runner=lambda: audit_release_candidates(
                cfg=cfg,
                quantity_col=quantity_col,
                prepared_input_path=prepared_path,
                inference_input_path=inference_path,
                candidate_standard_path=candidate_standard_path,
                candidate_enriched_path=candidate_enriched_path,
                run_id=run_id,
                logger=logger,
            ),
        )
        audit_path = require_artifact(
            result=audit_result,
            path_key="audit_path",
            consumer_step=WORKFLOW_STEPS[2],
            producer_product="Release candidate audit",
        )
        if audit_result.get("audit_passed") is not True:
            raise RuntimeError("Release candidate audit did not pass; publication blocked.")

        # ==================================================================
        # Step 4 — Publish ONLY the audited candidates and their metadata
        # ==================================================================
        publish_result = run_step(
            logger=logger,
            step_number=4,
            total_steps=TOTAL_WORKFLOW_STEPS,
            title=WORKFLOW_STEPS[3],
            runner=lambda: publish_release_datasets(
                cfg=cfg,
                candidate_standard_path=candidate_standard_path,
                candidate_enriched_path=candidate_enriched_path,
                audit_path=audit_path,
                standard_path=standard_path,
                enriched_path=enriched_path,
                run_id=run_id,
                checkpoint_dir=checkpoint_dir,
                force=force,
                logger=logger,
            ),
        )
        published_standard_path = require_artifact(
            result=publish_result,
            path_key="standard_path",
            consumer_step=WORKFLOW_STEPS[3],
            producer_product="published standard dataset",
        )
        published_enriched_path = require_artifact(
            result=publish_result,
            path_key="enriched_path",
            consumer_step=WORKFLOW_STEPS[3],
            producer_product="published enriched dataset",
        )

        # ==================================================================
        # Step 5 — Diagnostics (informational; never authorizes publication)
        # ==================================================================
        diagnostics_result = run_step(
            logger=logger,
            step_number=5,
            total_steps=TOTAL_WORKFLOW_STEPS,
            title=WORKFLOW_STEPS[4],
            runner=lambda: build_release_diagnostics(
                cfg=cfg,
                quantity_col=quantity_col,
                standard_path=published_standard_path,
                enriched_path=published_enriched_path,
                audit_path=audit_path,
                run_id=run_id,
                source_paths={
                    **source_paths,
                    "validation_prepared": prepared_path,
                    "validation_inference": inference_path,
                },
                force=force,
                checkpoint_dir=checkpoint_dir,
                logger=logger,
            ),
        )
        diagnostics_path = require_artifact(
            result=diagnostics_result,
            path_key="diagnostics_path",
            consumer_step=WORKFLOW_STEPS[4],
            producer_product="Release diagnostics",
        )

        # ==================================================================
        # Step 6 — Write Release report (descriptive, not approval authority)
        # ==================================================================
        report_result = run_step(
            logger=logger,
            step_number=6,
            total_steps=TOTAL_WORKFLOW_STEPS,
            title=WORKFLOW_STEPS[5],
            runner=lambda: build_release_report(
                cfg=cfg,
                quantity_col=quantity_col,
                standard_path=published_standard_path,
                enriched_path=published_enriched_path,
                audit_path=audit_path,
                diagnostics_path=diagnostics_path,
                run_id=run_id,
                force=force,
                logger=logger,
            ),
        )
        report_path = require_artifact(
            result=report_result,
            path_key="report_path",
            consumer_step="Release workflow completion",
            producer_product="Release decision report",
        )

        # Audit gating happened BEFORE publication. Completion additionally
        # requires both published artifacts, diagnostics, and report.
        release_completed = all(
            path.is_file()
            for path in (
                published_standard_path,
                published_enriched_path,
                audit_path,
                diagnostics_path,
                report_path,
            )
        )
        if not release_completed:
            raise RuntimeError("Release finished without complete publication artifacts.")

        workflow_elapsed = perf_counter() - workflow_start
        separator(logger)
        logger.info("%s Release workflow finished.", get_symbols("success"))
        logger.info("Standard dataset: %s", published_standard_path)
        logger.info("Enriched dataset: %s", published_enriched_path)
        logger.info("Audit: %s", audit_path)
        logger.info("Diagnostics: %s", diagnostics_path)
        logger.info("Report: %s", report_path)
        logger.info("Release completed: %s", release_completed)
        logger.info("Workflow duration: %.2fs", workflow_elapsed)
        separator(logger)

    return {
        "status": "completed",
        "run_id": run_id,
        "release_id": run_id,
        "release_completed": release_completed,
        "output_path": published_standard_path,
        "standard_path": published_standard_path,
        "enriched_path": published_enriched_path,
        "audit_path": audit_path,
        "diagnostics_path": diagnostics_path,
        "report_path": report_path,
        "latest_report_path": report_result.get("latest_report_path"),
        "audit_passed": True,
        "workflow_duration_seconds": workflow_elapsed,
    }
