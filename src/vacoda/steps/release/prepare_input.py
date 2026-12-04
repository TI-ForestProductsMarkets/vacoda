"""
vacoda.steps.release.prepare_input

Resolve the two validated inputs required by VACODA Release.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from vacoda.config.steps.release import ReleaseConfig
from vacoda.config.steps.validation import ValidationConfig
from vacoda.pipeline.checkpoint import (
    file_fingerprint,
    semantic_config_fingerprint,
    load_checkpoint,
    write_local_checkpoint,
)
from vacoda.steps.validation.training_sample import training_definition_name


def resolve_validation_inputs(validation_cfg: ValidationConfig) -> dict[str, Path]:
    """Temporary Validation → Release artifact-path resolver."""

    root = validation_cfg.product_path("prepared_input").parent.parent

    definition = (
        f"{training_definition_name(cfg=validation_cfg)}__loss_mae"
    )

    return {
        "prepared": validation_cfg.product_path("prepared_input"),
        "inference": (
            root / "model" / definition / "inference"
            / validation_cfg.product_path("inference").name
        ),
        "plausibility": (
            root / "diagnostics"
            / training_definition_name(cfg=validation_cfg)
            / validation_cfg.product_path("quantity_plausibility").name
        ),
    }

def _require_parquet(label: str, path: Path) -> None:
    """Check file presence and Parquet magic bytes without reading all rows."""
    if not path.is_file():
        raise FileNotFoundError(f"{label} parquet not found: {path}")
    if path.stat().st_size < 12:
        raise ValueError(f"{label} parquet is empty or truncated: {path}")
    with path.open("rb") as stream:
        header = stream.read(4)
        stream.seek(-4, 2)
        footer = stream.read(4)
    if header != b"PAR1" or footer != b"PAR1":
        raise ValueError(f"{label} is not a valid Parquet container: {path}")


def prepare_release_input(
    *,
    cfg: ReleaseConfig,
    validation_cfg: ValidationConfig,
    prepared_input_path: Path,
    inference_input_path: Path,
    run_id: str,
    checkpoint_dir: Path,
    logger,
) -> dict[str, Any]:
    """Resolve and verify the two Validation artifacts consumed by Release."""
    start = perf_counter()

    ## Check for a reusable checkpoint to avoid reprocessing the same inputs.
    prepared_path = Path(prepared_input_path)
    inference_path = Path(inference_input_path)
    checkpoint_path = checkpoint_dir / "prepare_input.json"

    config_fp = semantic_config_fingerprint(
        config={
            "release_scope": cfg.scope,
            "validation_training": validation_cfg.model.training_sample,
            "prepared_filename": str(prepared_path),
            "inference_filename": str(inference_path),
        }
    )

    input_fp = {
        "prepared": file_fingerprint(prepared_path, hash_file=True),
        "inference": file_fingerprint(inference_path, hash_file=True),
    }

    checkpoint = load_checkpoint(checkpoint_path)

    reusable = (
        checkpoint is not None
        and checkpoint.get("config") == config_fp
        and checkpoint.get("input") == input_fp
        and checkpoint.get("output") == input_fp["prepared"]
    )

    # Validate both inputs even when the checkpoint is reusable.
    _require_parquet("Validation Prepared", prepared_path)
    _require_parquet("Validation Inference", inference_path)

    ## if the checkpoint is reusable, we can skip writing a new one and return the existing information.
    if reusable:
        logger.info("REUSE — Release input preparation checkpoint matches.")

        return {
            "status": "reused",
            "run_id": run_id,
            "prepared_input_path": prepared_path,
            "inference_input_path": inference_path,
            "duration_seconds": perf_counter() - start,
        }

    logger.info("REBUILD — Release input verification checkpoint.")

    write_local_checkpoint(
        checkpoint_path=checkpoint_path,
        step_name="prepare_input",
        run_id=run_id,
        config=config_fp,
        input_fingerprint=input_fp,
        output_path=prepared_path,
    )

    logger.info("Release input preparation complete.")
    logger.info("  Validation Prepared: %s", prepared_path)
    logger.info("  Validation Inference: %s", inference_path)

    return {
        "status": "completed",
        "run_id": run_id,
        "prepared_input_path": prepared_path,
        "inference_input_path": inference_path,
        "duration_seconds": perf_counter() - start,
    }
