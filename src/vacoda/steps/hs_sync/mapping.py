"""
Prepare UN Comtrade / UNSD HS correspondence tables for VACODA HS-sync.

Raw Excel files are stored under:

    references/comtrade/hs_correlation_groups/raw/

Normalized CSV files are written under:

    references/comtrade/hs_correlation_groups/normalized/

The normalized files always use VACODA source -> target direction, e.g.:

    from_HS2002_to_HS2017.csv
    from_HS2007_to_HS2017.csv
    from_HS2012_to_HS2017.csv
    from_HS2022_to_HS2017.csv

For files whose raw direction is HS2017 -> older HS, the relationship labels
are reversed:

    1:1 -> 1:1
    n:1 -> 1:n
    1:n -> n:1
    n:n -> n:n
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from logging import Logger

import pandas as pd
from vacoda.config.steps.hs_sync import HsSyncConfig
import re
from vacoda.config.steps.hs_sync import HS_REVISION_YEARS

RELATIONSHIP_REVERSE = {
    "1:1": "1:1",
    "n:1": "1:n",
    "1:n": "n:1",
    "n:n": "n:n",
}


@dataclass(frozen=True)
class MappingSpec:
    raw_filename: str
    raw_source_col: str
    raw_target_col: str
    normalized_source_hs: str
    normalized_target_hs: str
    normalized_source_system: str
    normalized_target_system: str
    reverse_direction: bool



def discover_mapping_specs(
    raw_dir: Path,
    target_hs: str,
) -> list[MappingSpec]:
    """Discover direct UNSD correspondences for the target HS."""

    target_hs = target_hs.upper()

    if target_hs not in HS_REVISION_YEARS:
        raise ValueError(f"Unsupported target HS: {target_hs}")

    target_year = HS_REVISION_YEARS[target_hs]
    year_to_hs = {
        year: hs
        for hs, year in HS_REVISION_YEARS.items()
    }

    specs = []
    seen_sources = set()

    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".xls", ".xlsx"}:
            continue

        match = re.search(
            r"HS\s*(\d{4})\s*to\s*HS\s*(\d{4})",
            path.stem,
            flags=re.IGNORECASE,
        )

        if match is None:
            continue

        raw_source_year, raw_target_year = match.groups()

        # Only direct correspondences involving the selected target.
        if target_year not in (raw_source_year, raw_target_year):
            continue

        source_year = (
            raw_target_year
            if raw_source_year == target_year
            else raw_source_year
        )

        source_hs = year_to_hs.get(source_year)
        if source_hs is None or source_hs == target_hs:
            continue

        if source_hs in seen_sources:
            raise ValueError(
                f"Multiple raw workbooks found for {source_hs} → {target_hs}"
            )

        seen_sources.add(source_hs)

        specs.append(
            MappingSpec(
                raw_filename=path.name,
                raw_source_col=f"HS{raw_source_year}",
                raw_target_col=f"HS{raw_target_year}",
                normalized_source_hs=source_hs,
                normalized_target_hs=target_hs,
                normalized_source_system=f"HS{source_year}",
                normalized_target_system=f"HS{target_year}",
                reverse_direction=(raw_source_year == target_year),
            )
        )

    if not specs:
        raise FileNotFoundError(
            f"No direct UNSD correspondence workbooks for "
            f"{target_hs} found in {raw_dir}"
        )

    return sorted(
        specs,
        key=lambda spec: int(
            spec.normalized_source_system.removeprefix("HS")
        ),
    )



def _normalize_colname(value: object) -> str:
    """
    Normalize Excel header names.

    Examples:
        'HS 2022' -> 'HS2022'
        'HS2022'  -> 'HS2022'
        ' Relationship ' -> 'Relationship'
    """
    if pd.isna(value):
        return ""

    text = str(value).strip()
    text = " ".join(text.split())

    if text.upper().startswith("HS "):
        text = text.replace(" ", "")

    return text

def _clean_code(value: object) -> str | None:
    """
    Normalize HS code values to six-character strings.

    Handles Excel cases where codes may be read as numbers.
    """
    if pd.isna(value):
        return None

    text = str(value).strip()

    if text == "":
        return None

    # Excel sometimes reads HS codes as floats, e.g. 10121.0
    if text.endswith(".0"):
        text = text[:-2]

    # Keep only plain six-digit-like codes.
    if text.isdigit():
        text = text.zfill(6)

    return text

def _find_header_row(raw: pd.DataFrame, required_columns: set[str]) -> int:
    """
    Find the row containing the real header.

    UNSD sheets sometimes have a title row such as 'Between' before the
    actual header row. Column labels also vary between 'HS 2022' and 'HS2022'.
    """
    normalized_required = {
        _normalize_colname(col)
        for col in required_columns
    }

    for row_idx in range(len(raw)):
        values = {
            _normalize_colname(value)
            for value in raw.iloc[row_idx].tolist()
            if not pd.isna(value)
        }

        if normalized_required <= values:
            return row_idx

    raise ValueError(
        "Could not find header row containing columns: "
        + ", ".join(sorted(normalized_required))
    )


def read_relationship_sheet(
    path: Path,
    spec: MappingSpec,
) -> pd.DataFrame:
    """Discover and read the relationship-aware UNSD worksheet."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing raw mapping file: {path}")

    raw_source_col = _normalize_colname(spec.raw_source_col)
    raw_target_col = _normalize_colname(spec.raw_target_col)

    required_columns = {
        raw_source_col,
        raw_target_col,
        "Relationship",
    }

    with pd.ExcelFile(path) as workbook:
        for sheet_name in workbook.sheet_names:
            preview = pd.read_excel(
                workbook,
                sheet_name=sheet_name,
                header=None,
                dtype=str,
            )

            try:
                header_row = _find_header_row(
                    preview,
                    required_columns,
                )
            except ValueError:
                continue

            df = pd.read_excel(
                workbook,
                sheet_name=sheet_name,
                header=header_row,
                dtype=str,
            )

            df = df.rename(
                columns={
                    col: _normalize_colname(col)
                    for col in df.columns
                }
            )

            return df[
                [
                    raw_source_col,
                    raw_target_col,
                    "Relationship",
                ]
            ].copy()

    raise ValueError(
        f"No relationship-aware correlation worksheet found in "
        f"{path.name}. Expected columns: "
        f"{sorted(required_columns)}"
    )


def normalize_mapping(df: pd.DataFrame, spec: MappingSpec) -> pd.DataFrame:
    """
    Convert one raw UNSD mapping table to VACODA source -> target direction.
    """
    raw_source = _normalize_colname(spec.raw_source_col)
    raw_target = _normalize_colname(spec.raw_target_col)
    
    df = df.copy()

    df[raw_source] = df[raw_source].map(_clean_code)
    df[raw_target] = df[raw_target].map(_clean_code)
    
    df["Relationship"] = (df["Relationship"].astype(str).str.strip().str.lower().str.replace(r"\s+to\s+",":",regex=True,)
        .str.replace(r"\s*:\s*",":", regex=True,))

    df = df.dropna(subset=[raw_source, raw_target])
    valid_relationships = set(RELATIONSHIP_REVERSE)

    invalid = (df.loc[ ~df["Relationship"].isin(valid_relationships),"Relationship",]  .value_counts(dropna=False))

    if not invalid.empty:
        raise ValueError(
            f"{spec.raw_filename}: unrecognized relationship values:\n"
            f"{invalid.to_string()}"
        )


    if spec.reverse_direction:
        source_cmd = df[raw_target]
        target_cmd = df[raw_source]
        relationship = df["Relationship"].map(RELATIONSHIP_REVERSE)
    else:
        source_cmd = df[raw_source]
        target_cmd = df[raw_target]
        relationship = df["Relationship"]

    out = pd.DataFrame(
        {
            # Compatibility with your current coverage code.
            "code.source": source_cmd,
            "code.target": target_cmd,
            "Relationship": relationship,
            "adjustment": (f"{spec.normalized_source_system} to {spec.normalized_target_system}"),
            "group.id": pd.NA,

            # More explicit VACODA metadata.
            "source_hs": spec.normalized_source_hs,
            "target_hs": spec.normalized_target_hs,
            "source_system": spec.normalized_source_system,
            "target_system": spec.normalized_target_system,
            "relationship_original": df["Relationship"],
            "mapping_source": "UNSD_COMTRADE",
            "mapping_file": spec.raw_filename,
            "direction_reversed": spec.reverse_direction,
        }
    )

    out = out.drop_duplicates()
    out = out.sort_values(["code.source", "code.target"]).reset_index(drop=True)

    return out


def output_filename(spec: MappingSpec) -> str:
    return (
        f"from_{spec.normalized_source_system}_"
        f"to_{spec.normalized_target_system}.csv"
    )


def run_comtrade_mapping_preparation(
    *,
    cfg: HsSyncConfig,
    run_id: str,
    force: bool = False,
    logger: Logger,
) -> dict[str, object]:

    raw_dir = cfg.comtrade_hs_correlation_raw_dir()
    normalized_dir = cfg.comtrade_hs_correlation_normalized_dir()

    normalized_dir.mkdir(parents=True, exist_ok=True)
    specs = discover_mapping_specs(raw_dir=raw_dir,target_hs=cfg.scope.target_hs, )

    input_paths = {
        spec.raw_filename: raw_dir / spec.raw_filename
        for spec in specs
    }

    output_paths = {
        spec.raw_filename: (
            normalized_dir / output_filename(spec)
        )
        for spec in specs
    }

    for name, path in input_paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing raw mapping file ({name}): {path}"
            )
    
    logger.info("Preparing UN Comtrade / UNSD HS mappings")
    logger.info("Run ID: %s", run_id)
    logger.info("Raw directory:        %s", raw_dir)
    logger.info("Normalized directory: %s", normalized_dir)

    outputs: dict[str, object] = {
        "status": "started",
        "run_id": run_id,
        "raw_dir": raw_dir,
        "normalized_dir": normalized_dir,
        "files": {},
    }

    file_outputs: dict[str, dict[str, object]] = {}

    for spec in specs:
        raw_path = raw_dir / spec.raw_filename
        out_path = normalized_dir / output_filename(spec)

        logger.info("=" * 72)
        logger.info("Input: %s", raw_path.name)
        logger.info(
            "Output direction: %s -> %s",
            spec.normalized_source_system,
            spec.normalized_target_system,
        )
        logger.info("Reverse direction: %s", spec.reverse_direction)

        raw_df = read_relationship_sheet(raw_path, spec)
        normalized = normalize_mapping(raw_df, spec)

        normalized.to_csv(out_path, index=False)

        relationship_counts = (
            normalized["Relationship"]
            .value_counts()
            .rename_axis("Relationship")
            .reset_index(name="n_rows")
            .sort_values("Relationship")
        )

        logger.info("Rows written: %s", f"{len(normalized):,}")
        logger.info("Output: %s", out_path)
        logger.info(
            "Relationship counts:\n%s",
            relationship_counts.to_string(index=False),
        )

        file_outputs[spec.raw_filename] = {
            "status": "written",
            "input": raw_path,
            "output": out_path,
            "rows": len(normalized),
        }

    outputs["status"] = "completed"
    outputs["files"] = file_outputs

    logger.info("Comtrade HS mapping preparation complete.")

    return {
        "status": "completed",
        "run_id": run_id,
        "raw_dir": raw_dir,
        "normalized_dir": normalized_dir,
        "files": file_outputs,
    }
