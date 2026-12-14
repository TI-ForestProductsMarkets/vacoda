# src/vacoda/config/hs_sync.py

"""
vacoda.config.hs_sync

Class-based config reader for configs/hs_sync.yaml.

The YAML file is treated as the contract for the HS-sync layer.
This module converts the raw YAML dictionary into typed, convenient
dataclass objects used by workflow code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from vacoda.config.base import (
    get_step_config_path,
    load_yaml_config,
    require_bool,
    require_dict,
    require_float,
    require_int,
    require_str,
)
from vacoda.config.paths import get_data_dir, get_output_dir, get_repo_references_dir


HS_SYNC_CONFIG_PATH = get_step_config_path("hs_sync")


# ---------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------


def load_hs_sync_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load configs/hs_sync.yaml as a raw dictionary."""
    return load_yaml_config(config_path or HS_SYNC_CONFIG_PATH)

_OUTPUT_KIND_ALIASES = {
    "report": "reports",
    "reports": "reports",
    "manifest": "manifests",
    "manifests": "manifests",
    "figure": "figures",
    "figures": "figures",
    "log": "logs",
    "logs": "logs",
}


def _normalize_output_kind(kind: str) -> str:
    return _OUTPUT_KIND_ALIASES.get(kind.strip().lower(), kind.strip().lower())

def _block(
    cfg: dict[str, Any],
    key: str,
    *,
    required: bool = True,
) -> dict[str, Any]:
    value = cfg.get(key)

    if value is None:
        if required:
            raise KeyError(f"Missing required config block: {key!r}")
        return {}

    return require_dict(value, key=key)


def _optional_str(value: Any, *, key: str) -> str | None:
    if value is None:
        return None
    return require_str(value, key=key)


def _string_dict(value: Any, *, key: str) -> dict[str, str]:
    raw = require_dict(value, key=key)
    return {
        require_str(k, key=f"{key}.<key>"): require_str(v, key=f"{key}.{k}")
        for k, v in raw.items()
    }


# ---------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class TemplateContext:
    """Template values available to YAML filenames/subdirs."""

    target_hs: str

    @property
    def target_hs_upper(self) -> str:
        return self.target_hs.upper()

    @property
    def target_hs_lower(self) -> str:
        return self.target_hs.lower()

    def render(self, value: str) -> str:
        """Render YAML templates like {target_hs_lower}."""
        return value.format(
            target_hs=self.target_hs_upper,
            target_hs_upper=self.target_hs_upper,
            target_hs_lower=self.target_hs_lower,
        )


# ---------------------------------------------------------------------
# Generic reusable config blocks
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class StagePathConfig:
    stage: str
    subdir: str = ""
    pattern: str | None = None
    format: str | None = None

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        key: str,
        default_stage: str | None = None,
        default_subdir: str = "",
        default_pattern: str | None = None,
        default_format: str | None = None,
        context: TemplateContext | None = None,
    ) -> "StagePathConfig":
        stage = require_str(
            cfg.get("stage", default_stage),
            key=f"{key}.stage",
        )

        subdir = require_str(
            cfg.get("subdir", default_subdir),
            key=f"{key}.subdir",
            allow_empty=True,
        )

        if context is not None:
            subdir = context.render(subdir)

        pattern = cfg.get("pattern", default_pattern)
        fmt = cfg.get("format", default_format)

        return cls(
            stage=stage,
            subdir=subdir,
            pattern=_optional_str(pattern, key=f"{key}.pattern"),
            format=_optional_str(fmt, key=f"{key}.format"),
        )

    def resolve_data_dir(self) -> Path:
        base = get_data_dir(self.stage)
        return base / self.subdir if self.subdir else base


@dataclass(frozen=True)
class ArtifactConfig:
    kind: str
    enable: bool = True
    subdir: str = ""
    filename: str | None = None
    timestamp: bool = True
    write_latest: bool = True
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        key: str,
        default_kind: str = "report",
        default_filename: str | None = None,
        context: TemplateContext | None = None,
    ) -> "ArtifactConfig":

        kind = require_str(
                cfg.get("kind", default_kind),
                key=f"{key}.kind",
                ).strip().lower()

        subdir = require_str(
            cfg.get("subdir", ""),
            key=f"{key}.subdir",
            allow_empty=True,
        )

        filename = cfg.get("filename", default_filename)
        if filename is not None:
            filename = require_str(filename, key=f"{key}.filename")
            if context is not None:
                filename = context.render(filename)

        if context is not None:
            subdir = context.render(subdir)

        return cls(
            kind=kind,
            subdir=subdir,
            filename=filename,
            timestamp=require_bool(
                cfg.get("timestamp", True),
                key=f"{key}.timestamp",
            ),
            write_latest=require_bool(
                cfg.get("write_latest", True),
                key=f"{key}.write_latest",
            ),
            options=require_dict(
                cfg.get("options", {}),
                key=f"{key}.options",
            ),
        )

    def resolve_output_dir(self) -> Path:
        base = get_output_dir(_normalize_output_kind(self.kind))
        return base / self.subdir if self.subdir else base


@dataclass(frozen=True)
class WriteConfig:
    csv: bool = True
    parquet: bool = False
    overwrite: bool = True
    timestamp: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], *, key: str) -> "WriteConfig":
        return cls(
            csv=require_bool(cfg.get("csv", True), key=f"{key}.csv"),
            parquet=require_bool(
                cfg.get("parquet", False),
                key=f"{key}.parquet",
            ),
            overwrite=require_bool(
                cfg.get("overwrite", True),
                key=f"{key}.overwrite",
            ),
            timestamp=require_bool(
                cfg.get("timestamp", False),
                key=f"{key}.timestamp",
            ),
        )


# ---------------------------------------------------------------------
# Global config blocks
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ScopeConfig:
    target_hs: str
    min_year: int
    max_year: int

    @classmethod
    def from_pipeline_scope(cls, scope: Any) -> "ScopeConfig":
        return cls(
            target_hs=require_str(scope.target_hs, key="pipeline.scope.target_hs").strip().upper(),
            min_year=require_int(scope.min_year, key="pipeline.scope.min_year"),
            max_year=require_int(scope.max_year, key="pipeline.scope.max_year"),
        )


@dataclass(frozen=True)
class EngineConfig:
    name: str
    threads: int

    @classmethod
    def from_pipeline_engine(cls, engine: Any) -> "EngineConfig":
        return cls(
            name=require_str(engine.name, key="pipeline.engine.name").strip().lower(),
            threads=require_int(engine.threads, key="pipeline.engine.threads", min_value=1),
        )


@dataclass(frozen=True)
class ProgressConfig:
    enabled: bool = True

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "ProgressConfig":
        return cls(
            enabled=require_bool(
                cfg.get("enabled", True),
                key="progress.enabled",
            )
        )


@dataclass(frozen=True)
class ColumnsConfig:
    year: str
    hs: str
    cmd: str
    value: str

    reporter: str
    reporter_iso: str
    reporter_desc: str

    hs_search: str
    is_original_hs: str

    flow: str

    net_weight: str

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
    ) -> "ColumnsConfig":
        return cls(
            year=require_str(
                cfg.get("year"),
                key="global.columns.year",
            ),
            hs=require_str(
                cfg.get("hs"),
                key="global.columns.hs",
            ),
            cmd=require_str(
                cfg.get("cmd"),
                key="global.columns.cmd",
            ),
            value=require_str(
                cfg.get("value"),
                key="global.columns.value",
            ),
            reporter=require_str(
                cfg.get("reporter"),
                key="global.columns.reporter",
            ),
            reporter_iso=require_str(
                cfg.get("reporter_iso"),
                key="global.columns.reporter_iso",
            ),
            reporter_desc=require_str(
                cfg.get("reporter_desc"),
                key="global.columns.reporter_desc",
            ),
            hs_search=require_str(
                cfg.get("hs_search"),
                key="global.columns.hs_search",
            ),
            is_original_hs=require_str(
                cfg.get("is_original_hs"),
                key="global.columns.is_original_hs",
            ),
            flow=require_str(
                cfg.get("flow"),
                key="global.columns.flow",
            ),
            net_weight=require_str(
                cfg.get("net_weight"),
                key="global.columns.net_weight",
            ),
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "year": self.year,
            "hs": self.hs,
            "cmd": self.cmd,
            "value": self.value,
            "reporter": self.reporter,
            "reporter_iso": self.reporter_iso,
            "reporter_desc": self.reporter_desc,
            "hs_search": self.hs_search,
            "is_original_hs": self.is_original_hs,
            "flow": self.flow,
            "net_weight": self.net_weight,
        }


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    subdir: str = ""
    file: str | None = None
    timestamp: bool = True

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "LoggingConfig":
        return cls(
            level=require_str(
                cfg.get("level", "INFO"),
                key="logging.level",
            ).strip().upper(),
            subdir=require_str(
                cfg.get("subdir", ""),
                key="logging.subdir",
                allow_empty=True,
            ),
            file=_optional_str(cfg.get("file"), key="logging.file"),
            timestamp=require_bool(
                cfg.get("timestamp", True),
                key="logging.timestamp",
            ),
        )

    def resolve_log_dir(self) -> Path:
        base = get_output_dir("logs")
        if not self.subdir:
            return base

        subdir_path = Path(self.subdir)
        parts = list(subdir_path.parts)

        # Treat "logs/..." as already anchored at output.logs root.
        if parts and parts[0].lower() == "logs":
            parts = parts[1:]

        return base / Path(*parts) if parts else base

    def resolve_log_file(self) -> Path | None:
        if self.file is None:
            return None
        return self.resolve_log_dir() / self.file

# ---------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class CoverageMappingColumnsConfig:
    source_cmd: str
    target_cmd: str
    relationship: str
    adjustment: str
    group_id: str

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "CoverageMappingColumnsConfig":
        return cls(
            source_cmd=require_str(
                cfg.get("source_cmd", "code.source"),
                key="coverage.mappings.columns.source_cmd",
            ),
            target_cmd=require_str(
                cfg.get("target_cmd", "code.target"),
                key="coverage.mappings.columns.target_cmd",
            ),
            relationship=require_str(
                cfg.get("relationship", "Relationship"),
                key="coverage.mappings.columns.relationship",
            ),
            adjustment=require_str(
                cfg.get("adjustment", "adjustment"),
                key="coverage.mappings.columns.adjustment",
            ),
            group_id=require_str(
                cfg.get("group_id", "group.id"),
                key="coverage.mappings.columns.group_id",
            ),
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "source_cmd": self.source_cmd,
            "target_cmd": self.target_cmd,
            "relationship": self.relationship,
            "adjustment": self.adjustment,
            "group_id": self.group_id,
        }


HS_REVISION_YEARS = {
    "H0": "1992",
    "H1": "1996",
    "H2": "2002",
    "H3": "2007",
    "H4": "2012",
    "H5": "2017",
    "H6": "2022",
}


def expected_hs_mapping_files(
    raw_dir: Path,
    target_hs: str,
) -> dict[str, str]:
    """Derive expected normalized filenames from raw UNSD workbooks."""

    target = target_hs.upper()
    target_year = HS_REVISION_YEARS[target]

    year_to_hs = {
        year: hs
        for hs, year in HS_REVISION_YEARS.items()
    }

    files = {}

    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() not in {".xls", ".xlsx"}:
            continue

        match = re.search(
            r"HS\s*(\d{4})\s*to\s*HS\s*(\d{4})",
            path.stem,
            flags=re.IGNORECASE,
        )

        if match is None:
            continue

        year_a, year_b = match.groups()

        if target_year not in (year_a, year_b):
            continue

        source_year = year_b if year_a == target_year else year_a
        source_hs = year_to_hs.get(source_year)

        if source_hs is None or source_hs == target:
            continue

        key = f"{source_hs}_to_{target}"
        filename = f"from_HS{source_year}_to_HS{target_year}.csv"

        if key in files:
            raise ValueError(f"Duplicate raw mapping for {key}")

        files[key] = filename

    if not files:
        raise FileNotFoundError(
            f"No source workbooks found for target {target} in {raw_dir}"
        )

    return dict(sorted(files.items()))


def discover_hs_mapping_files(
    mapping_dir: Path,
    target_hs: str,
) -> dict[str, str]:
    target = target_hs.upper()

    if target not in HS_REVISION_YEARS:
        raise ValueError(f"Unsupported target HS revision: {target}")

    target_year = HS_REVISION_YEARS[target]
    year_to_revision = {
        year: revision
        for revision, year in HS_REVISION_YEARS.items()
    }

    discovered = {}

    for path in sorted(mapping_dir.glob(f"from_HS*_to_HS{target_year}.csv")):
        source_year = path.name.split("_to_")[0].removeprefix("from_HS")
        source_hs = year_to_revision.get(source_year)

        if source_hs is None or source_hs == target:
            continue

        key = f"{source_hs}_to_{target}"
        if key in discovered:
            raise ValueError(f"Duplicate HS mapping for {key}")

        discovered[key] = path.name

    if not discovered:
        raise FileNotFoundError(
            f"No normalized HS mapping CSVs targeting {target} "
            f"({target_year}) found in {mapping_dir}"
        )

    return discovered



@dataclass(frozen=True)
class CoverageMappingsConfig:
    stage: str
    references_root: str
    subdir: str
    files: dict[str, str]
    columns: CoverageMappingColumnsConfig

    @classmethod
    def from_dict(cls, 
                  cfg: dict[str, Any],
                  *,
                target_hs: str,
            ) -> "CoverageMappingsConfig":
        return cls(
            stage=require_str(
                cfg.get("stage", "references"),
                key="coverage.mappings.stage",
            ),
            references_root=require_str(
                cfg.get("references_root", "data"),
                key="coverage.mappings.references_root",
            ).strip().lower(),
            subdir=require_str(
                cfg.get("subdir", ""),
                key="coverage.mappings.subdir",
                allow_empty=True,
            ),
            files=_string_dict(
                cfg["files"],
                key="coverage.mappings.files",
            ) if "files" in cfg else expected_hs_mapping_files(
                (get_repo_references_dir() / cfg["subdir"]).parent / "raw",
                target_hs,
            ),
            columns=CoverageMappingColumnsConfig.from_dict(
                require_dict(
                    cfg.get("columns", {}),
                    key="coverage.mappings.columns",
                )
            ),
        )


    def resolve_dir(self) -> Path:
        if self.stage != "references" or self.references_root != "repo":
            raise ValueError(
                "HS Sync mappings must use stage='references' "
                "and references_root='repo'."
            )

        base = get_repo_references_dir()
        return base / self.subdir if self.subdir else base


    def resolve_files(self) -> dict[str, Path]:
        root = self.resolve_dir()
        return {name: root / filename for name, filename in self.files.items()}


@dataclass(frozen=True)
class CoverageCategoriesConfig:
    easy_without_weights: list[str]
    needs_weights: list[str]
    missing: list[str]

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "CoverageCategoriesConfig":
        def parse_list(name: str, default: list[str]) -> list[str]:
            value = cfg.get(name, default)
            if not isinstance(value, list):
                raise TypeError(f"coverage.categories.{name} must be a list.")
            return [
                require_str(item, key=f"coverage.categories.{name}")
                for item in value
            ]

        return cls(
            easy_without_weights=parse_list(
                "easy_without_weights",
                ["already_target", "1:1", "n:1"],
            ),
            needs_weights=parse_list("needs_weights", ["1:n", "n:n"]),
            missing=parse_list("missing", ["missing_mapping"]),
        )


@dataclass(frozen=True)
class ProductConfig:
    name: str
    enabled: bool
    kind: str
    filename: str
    write: bool
    depends_on: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        name: str,
        cfg: dict[str, Any],
        *,
        context: TemplateContext,
    ) -> "ProductConfig":
        filename = require_str(
            cfg.get("filename"),
            key=f"products.{name}.filename",
        )

        return cls(
            name=name,
            enabled=require_bool(
                cfg.get("enabled", False),
                key=f"products.{name}.enabled",
            ),
            kind=require_str(
                cfg.get("kind", "derived"),
                key=f"products.{name}.kind",
            ).strip().lower(),
            depends_on=_optional_str(
                cfg.get("depends_on"),
                key=f"products.{name}.depends_on",
            ),
            filename=context.render(filename),
            write=require_bool(
                cfg.get("write", True),
                key=f"products.{name}.write",
            ),
            options=require_dict(
                cfg.get("options", {}),
                key=f"products.{name}.options",
            ),
        )

    def resolve_output_dir(self, default_dir: Path) -> Path:
        return default_dir

@dataclass(frozen=True)
class CoverageConfig:
    enabled: bool
    target_hs: str
    min_year: int
    max_year: int
    input: StagePathConfig
    mappings: CoverageMappingsConfig
    categories: CoverageCategoriesConfig
    output: StagePathConfig
    write: WriteConfig
    artifact: ArtifactConfig
    products: dict[str, ProductConfig]

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        scope: ScopeConfig,
    ) -> "CoverageConfig":
        target_hs = scope.target_hs

        # target_hs is governed by global.scope.target_hs.
        # If coverage.target_hs is still present during migration, require equality.
        coverage_target_hs = cfg.get("target_hs")
        if coverage_target_hs is not None:
            parsed = require_str(
                coverage_target_hs,
                key="coverage.target_hs",
            ).strip().upper()
            if parsed != target_hs:
                raise ValueError(
                    "coverage.target_hs must match global.scope.target_hs "
                    f"({target_hs!r}); got {parsed!r}."
                )

        if "min_year" in cfg or "max_year" in cfg:
            raise ValueError(
                "coverage.min_year and coverage.max_year must be defined in "
                "pipeline.yaml scope and are not overridable in hs_sync.yaml."
            )

        context = TemplateContext(target_hs=target_hs)

        return cls(
            enabled=require_bool(
                cfg.get("enabled", False),
                key="coverage.enabled",
            ),
            target_hs=target_hs,
            min_year=scope.min_year,
            max_year=scope.max_year,
            input=StagePathConfig.from_dict(
                require_dict(cfg.get("input", {}), key="coverage.input"),
                key="coverage.input",
                default_stage="raw",
                context=context,
            ),
            mappings=CoverageMappingsConfig.from_dict(
                require_dict(cfg.get("mappings", {}), key="coverage.mappings"),
                target_hs=target_hs,
            ),
            categories=CoverageCategoriesConfig.from_dict(
                require_dict(cfg.get("categories", {}), key="coverage.categories")
            ),
            output=StagePathConfig.from_dict(
                require_dict(cfg.get("output", {}), key="coverage.output"),
                key="coverage.output",
                default_stage="interim",
                context=context,
            ),
            write=WriteConfig.from_dict(
                require_dict(cfg.get("write", {}), key="coverage.write"),
                key="coverage.write",
            ),
            artifact=ArtifactConfig.from_dict(
                require_dict(cfg.get("artifact", {}), key="coverage.artifact"),
                key="coverage.artifact",
                default_kind="report",
                default_filename="{target_hs_lower}_mapping_coverage_report",
                context=context,
            ),
            products={
                name: ProductConfig.from_dict(name, cfg, context=context)
                for name, cfg in require_dict(cfg.get("products", {}), key="coverage.products").items()
            }
        )


# ---------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class WeightsStrategyConfig:
    name: str

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "WeightsStrategyConfig":
        return cls(
            name=require_str(
                cfg.get("name", "equal_split"),
                key="weights.strategy.name",
            ).strip().lower(),
        )


@dataclass(frozen=True)
class WeightsInputConfig:
    coverage_product: str
    mappings: str
    equal_split_product: str
    complete_mapping_product: str

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "WeightsInputConfig":
        return cls(
            coverage_product=require_str(
                cfg.get("coverage_product", "source_code_coverage"),
                key="weights.input.coverage_product",
            ),
            mappings=require_str(
                cfg.get("mappings", "coverage.mappings"),
                key="weights.input.mappings",
            ),
            equal_split_product=require_str(
                cfg.get("equal_split_product"),
                key="weights.input.equal_split_product",
            ),
            complete_mapping_product=require_str(
                cfg.get("complete_mapping_product"),
                key="weights.input.complete_mapping_product",
            ),
        )


@dataclass(frozen=True)
class WeightsProductConfig:
    name: str
    enabled: bool
    filename: str

    @classmethod
    def from_dict(
        cls,
        name: str,
        cfg: dict[str, Any],
        *,
        context: TemplateContext,
    ) -> "WeightsProductConfig":
        return cls(
            name=name,
            enabled=require_bool(
                cfg.get("enabled", False),
                key=f"weights.products.{name}.enabled",
            ),
            filename=context.render(
                require_str(
                    cfg.get("filename"),
                    key=f"weights.products.{name}.filename",
                )
            ),
        )


@dataclass(frozen=True)
class WeightsArtifactConfig:
    kind: str
    subdir: str
    equal_split_audit_filename: str
    complete_weights_audit_filename: str
    timestamp: bool
    write_latest: bool

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        context: TemplateContext,
    ) -> "WeightsArtifactConfig":
        return cls(
            kind=require_str(
                cfg.get("kind", "manifest"),
                key="weights.artifact.kind",
            ).strip().lower(),
            subdir=context.render(
                require_str(
                    cfg.get("subdir", ""),
                    key="weights.artifact.subdir",
                    allow_empty=True,
                )
            ),
            equal_split_audit_filename=context.render(
                require_str(
                    cfg.get("equal_split_audit_filename"),
                    key="weights.artifact.equal_split_audit_filename",
                )
            ),
            complete_weights_audit_filename=context.render(
                require_str(
                    cfg.get("complete_weights_audit_filename"),
                    key="weights.artifact.complete_weights_audit_filename",
                )
            ),
            timestamp=require_bool(
                cfg.get("timestamp", True),
                key="weights.artifact.timestamp",
            ),
            write_latest=require_bool(
                cfg.get("write_latest", True),
                key="weights.artifact.write_latest",
            ),
        )

    def resolve_output_dir(self) -> Path:
        base = get_output_dir(_normalize_output_kind(self.kind))
        return base / self.subdir if self.subdir else base


@dataclass(frozen=True)
class WeightsConfig:
    enabled: bool
    target_hs: str
    strategy: WeightsStrategyConfig
    input: WeightsInputConfig
    output: StagePathConfig
    write: WriteConfig
    products: dict[str, WeightsProductConfig]
    artifact: WeightsArtifactConfig

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        scope: ScopeConfig,
    ) -> "WeightsConfig":
        target_hs = scope.target_hs

        # target_hs is governed by global.scope.target_hs.
        # If weights.target_hs is still present during migration, require equality.
        weights_target_hs = cfg.get("target_hs")
        if weights_target_hs is not None:
            parsed = require_str(
                weights_target_hs,
                key="weights.target_hs",
            ).strip().upper()
            if parsed != target_hs:
                raise ValueError(
                    "weights.target_hs must match global.scope.target_hs "
                    f"({target_hs!r}); got {parsed!r}."
                )

        context = TemplateContext(target_hs=target_hs)

        return cls(
            enabled=require_bool(
                cfg.get("enabled", False),
                key="weights.enabled",
            ),
            target_hs=target_hs,
            strategy=WeightsStrategyConfig.from_dict(
                require_dict(
                    cfg.get("strategy", {}),
                    key="weights.strategy",
                )
            ),
            input=WeightsInputConfig.from_dict(
                require_dict(
                    cfg.get("input", {}),
                    key="weights.input",
                )
            ),
            output=StagePathConfig.from_dict(
                require_dict(
                    cfg.get("output", {}),
                    key="weights.output",
                ),
                key="weights.output",
                default_stage="interim",
                context=context,
            ),
            write=WriteConfig.from_dict(
                require_dict(
                    cfg.get("write", {}),
                    key="weights.write",
                ),
                key="weights.write",
            ),
            products={
                name: WeightsProductConfig.from_dict(name, item_cfg, context=context)
                for name, item_cfg in require_dict(
                    cfg.get("products", {}),
                    key="weights.products",
                ).items()
            },
            artifact=WeightsArtifactConfig.from_dict(
                require_dict(
                    cfg.get("artifact", {}),
                    key="weights.artifact",
                ),
                context=context,
            ),
        )


@dataclass(frozen=True)
class ApplyInputConfig:
    trade_data: str
    weights: str
    output_product: str

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "ApplyInputConfig":
        return cls(
            trade_data=require_str(
                cfg.get("trade_data", "coverage.input"),
                key="apply.input.trade_data",
            ),
            weights=require_str(
                cfg.get("weights", "weights.complete_mapping_weights"),
                key="apply.input.weights",
            ),
            output_product=require_str(
                cfg.get("output_product"),
                key="apply.input.output_product",
            ),
        )


@dataclass(frozen=True)
class ApplyWriteConfig:
    format: str
    overwrite: bool

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "ApplyWriteConfig":
        return cls(
            format=require_str(
                cfg.get("format", "parquet"),
                key="apply.write.format",
            ).strip().lower(),
            overwrite=require_bool(
                cfg.get("overwrite", True),
                key="apply.write.overwrite",
            ),
        )


@dataclass(frozen=True)
class ApplyProductConfig:
    name: str
    enabled: bool
    filename: str

    @classmethod
    def from_dict(
        cls,
        name: str,
        cfg: dict[str, Any],
        *,
        context: TemplateContext,
    ) -> "ApplyProductConfig":
        return cls(
            name=name,
            enabled=require_bool(
                cfg.get("enabled", False),
                key=f"apply.products.{name}.enabled",
            ),
            filename=context.render(
                require_str(
                    cfg.get("filename"),
                    key=f"apply.products.{name}.filename",
                )
            ),
        )


@dataclass(frozen=True)
class ApplyArtifactConfig:
    kind: str
    subdir: str
    audit_filename: str
    integrity_audit_filename: str
    timestamp: bool
    write_latest: bool

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        context: TemplateContext,
    ) -> "ApplyArtifactConfig":
        return cls(
            kind=require_str(
                cfg.get("kind", "manifest"),
                key="apply.artifact.kind",
            ).strip().lower(),
            subdir=context.render(
                require_str(
                    cfg.get("subdir", ""),
                    key="apply.artifact.subdir",
                    allow_empty=True,
                )
            ),
            audit_filename=context.render(
                require_str(
                    cfg.get("audit_filename"),
                    key="apply.artifact.audit_filename",
                )
            ),
            integrity_audit_filename=context.render(
                require_str(
                    cfg.get("integrity_audit_filename"),
                    key="apply.artifact.integrity_audit_filename",
                )
            ),
            timestamp=require_bool(
                cfg.get("timestamp", True),
                key="apply.artifact.timestamp",
            ),
            write_latest=require_bool(
                cfg.get("write_latest", True),
                key="apply.artifact.write_latest",
            ),
        )

    def resolve_output_dir(self) -> Path:
        base = get_output_dir(_normalize_output_kind(self.kind))
        return base / self.subdir if self.subdir else base


@dataclass(frozen=True)
class ApplyConfig:
    enabled: bool
    target_hs: str
    input: ApplyInputConfig
    output: StagePathConfig
    write: ApplyWriteConfig
    products: dict[str, ApplyProductConfig]
    artifact: ApplyArtifactConfig

    @classmethod
    def from_dict(
        cls,
        cfg: dict[str, Any],
        *,
        scope: ScopeConfig,
    ) -> "ApplyConfig":
        target_hs = scope.target_hs

        # target_hs is governed by global.scope.target_hs.
        # If apply.target_hs is still present during migration, require equality.
        apply_target_hs = cfg.get("target_hs")
        if apply_target_hs is not None:
            parsed = require_str(
                apply_target_hs,
                key="apply.target_hs",
            ).strip().upper()
            if parsed != target_hs:
                raise ValueError(
                    "apply.target_hs must match global.scope.target_hs "
                    f"({target_hs!r}); got {parsed!r}."
                )

        context = TemplateContext(target_hs=target_hs)

        return cls(
            enabled=require_bool(
                cfg.get("enabled", False),
                key="apply.enabled",
            ),
            target_hs=target_hs,
            input=ApplyInputConfig.from_dict(
                require_dict(
                    cfg.get("input", {}),
                    key="apply.input",
                )
            ),
            output=StagePathConfig.from_dict(
                require_dict(
                    cfg.get("output", {}),
                    key="apply.output",
                ),
                key="apply.output",
                default_stage="interim",
                context=context,
            ),
            write=ApplyWriteConfig.from_dict(
                require_dict(
                    cfg.get("write", {}),
                    key="apply.write",
                )
            ),
            products={
                name: ApplyProductConfig.from_dict(name, item_cfg, context=context)
                for name, item_cfg in require_dict(
                    cfg.get("products", {}),
                    key="apply.products",
                ).items()
            },
            artifact=ApplyArtifactConfig.from_dict(
                require_dict(
                    cfg.get("artifact", {}),
                    key="apply.artifact",
                ),
                context=context,
            ),
        )

# ---------------------------------------------------------------------
# Main config object
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class HsSyncConfig:
    raw: dict[str, Any]

    scope: ScopeConfig
    engine: EngineConfig
    progress: ProgressConfig
    columns: ColumnsConfig
    logging: LoggingConfig

    coverage: CoverageConfig
    weights: WeightsConfig
    apply: ApplyConfig

    artifacts: ArtifactConfig

    references: dict[str, Any]

    @classmethod
    def from_yaml(
            cls,
            config_path: Path | None = None,
            *,
            scope: Any | None = None,
            engine: Any | None = None) -> "HsSyncConfig":
            return cls.from_dict(
                    load_hs_sync_config(config_path),
                    scope=scope,
                    engine=engine,
                )

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, scope: Any | None = None, engine: Any | None = None) -> "HsSyncConfig":
        global_cfg = _block(raw, "global")

        if scope is None:
            raise ValueError("HsSyncConfig requires pipeline scope.")
        if engine is None:
            raise ValueError("HsSyncConfig requires pipeline engine.")

        parsed_scope = ScopeConfig.from_pipeline_scope(scope)
        parsed_engine = EngineConfig.from_pipeline_engine(engine)
        
        coverage = CoverageConfig.from_dict(
            _block(raw, "coverage"),
            scope=parsed_scope,
        )

        weights_cfg = require_dict(raw.get("weights", {}), key="weights")
        apply_cfg = require_dict(raw.get("apply", {}), key="apply")
        artifacts_cfg = require_dict(
            raw.get("artifacts", {}),
            key="artifacts",
        )
        
        return cls(
            raw=raw,
            scope=parsed_scope,
            engine=parsed_engine,
            progress=ProgressConfig.from_dict(_block(global_cfg, "progress", required=False)),
            columns=ColumnsConfig.from_dict(_block(global_cfg, "columns")),
            logging=LoggingConfig.from_dict(_block(global_cfg, "logging", required=False)),
            coverage=coverage,
            weights=WeightsConfig.from_dict(
                weights_cfg,
                scope=parsed_scope,
            ),
            apply=ApplyConfig.from_dict(
                apply_cfg,
                scope=parsed_scope,
            ),
            artifacts=ArtifactConfig.from_dict(
                artifacts_cfg,
                key="artifacts",
                default_kind="reports",
                default_filename=(
                    "target_{target_hs_lower}_hs_sync_decision_report"
                ),
                context=TemplateContext(
                    target_hs=parsed_scope.target_hs
                ),
            ),
                    references=_block(raw, "references", required=False),
                )
    @property
    def target_hs(self) -> str:
        """Effective target HS from global.scope.target_hs."""
        return self.scope.target_hs

    @property
    def template_context(self) -> TemplateContext:
        return TemplateContext(target_hs=self.target_hs)

    def render(self, value: str) -> str:
        return self.template_context.render(value)

    def product(self, name: str) -> ProductConfig:
        try:
            return self.coverage.products[name]
        except KeyError as exc:
            raise KeyError(f"Unknown coverage product: {name!r}") from exc

    def is_product_enabled(self, name: str, *, default: bool = False) -> bool:
        product = self.coverage.products.get(name)
        if product is None:
            return default
        return product.enabled

    def enabled_products(self) -> list[str]:
        return [
            product_name
            for product_name, product in self.coverage.products.items()
            if product.enabled
        ]

    def product_filename(self, name: str) -> str:
        return self.product(name).filename

    def product_options(self, name: str) -> dict[str, Any]:
        return self.product(name).options

    def product_write_enabled(self, name: str, *, default: bool = True) -> bool:
        product = self.coverage.products.get(name)
        if product is None:
            return default
        return product.write

    def product_dependency(self, name: str) -> str | None:
        return self.product(name).depends_on

    def product_output_dir(self, name: str, *, default_dir: Path) -> Path:
        return self.product(name).resolve_output_dir(default_dir)

    def coverage_output_dir(self) -> Path:
        return self.coverage.output.resolve_data_dir()

    def raw_mapping_file_paths(self) -> list[Path]:
        raw_dir = self.comtrade_hs_correlation_raw_dir()

        if not raw_dir.exists():
            raise FileNotFoundError(f"Expected raw mapping directory does not exist: {raw_dir}")

        return sorted(path for path in raw_dir.iterdir() if path.is_file())
        
    def coverage_input_dir(self) -> Path:
        return self.coverage.input.resolve_data_dir()

    def coverage_mapping_dir(self) -> Path:
        return self.coverage.mappings.resolve_dir()

    def coverage_mapping_file_paths(self) -> list[Path]:
        mapping_dir = self.coverage_mapping_dir()

        return [
            mapping_dir / filename
            for filename in self.coverage.mappings.files.values()
        ]

    def coverage_mapping_files(self) -> dict[str, Path]:
        return self.coverage.mappings.resolve_files()

    def weights_output_dir(self) -> Path:
        return self.weights.output.resolve_data_dir()

    @staticmethod
    def _filename_with_ext(filename: str, ext: str) -> str:
        """
        Normalize a configured filename token.

        If filename already includes any suffix (e.g. '.csv', '.parquet'),
        return it unchanged. Otherwise append the requested extension.
        """
        name = require_str(filename, key="filename").strip()
        if Path(name).suffix:
            return name

        normalized_ext = ext.lstrip(".")
        return f"{name}.{normalized_ext}"

    def weights_product_path(self, name: str, *, ext: str = "csv") -> Path:
        product = self.weights.products.get(name)
        if product is None:
            raise KeyError(f"Unknown weights product: {name!r}")

        return self.weights_output_dir() / self._filename_with_ext(product.filename, ext)

    def weights_equal_split_weights_path(self) -> Path:
        product_name = self.weights.input.equal_split_product

        if product_name not in self.weights.products:
            raise KeyError(
                "Missing required config: "
                f"weights.products.{product_name}. "
                "Define this product in configs/hs_sync.yaml."
            )

        return self.weights_product_path(product_name)

    def weights_complete_mapping_weights_path(self) -> Path:
        product_name = self.weights.input.complete_mapping_product

        if product_name not in self.weights.products:
            raise KeyError(
                "Missing required config: "
                f"weights.products.{product_name}. "
                "Define this product in configs/hs_sync.yaml."
            )

        return self.weights_product_path(product_name)

    def weights_equal_split_audit_path(self) -> Path:
        return self.weights_artifact_output_dir() / self._filename_with_ext(
            self.weights.artifact.equal_split_audit_filename,
            "csv",
        )

    def weights_complete_mapping_audit_path(self) -> Path:
        return self.weights_artifact_output_dir() / self._filename_with_ext(
            self.weights.artifact.complete_weights_audit_filename,
            "csv",
        )

    def weights_artifact_output_dir(self) -> Path:
        return self.weights.artifact.resolve_output_dir()

    def weights_input_coverage_path(self) -> Path:
        filename = self.weights.products.get(
            self.weights.input.coverage_product
        )

        if filename is not None:
            coverage_filename = filename.filename
        else:
            coverage_filename = self.product_filename(
                self.weights.input.coverage_product
            )

        return self.coverage_output_dir() / self._filename_with_ext(
            coverage_filename,
            "csv",
        )

    def apply_output_dir(self) -> Path:
        return self.apply.output.resolve_data_dir()

    def _resolve_stage_path_reference(
        self,
        ref: str,
        *,
        key: str,
    ) -> Path:
        parts = [part.strip() for part in ref.split(".") if part.strip()]
        if len(parts) < 2:
            raise ValueError(
                f"{key} must be a dotted stage reference like 'coverage.input', got {ref!r}."
            )

        current: Any = self

        for part in parts:
            if isinstance(current, dict):
                if part not in current:
                    raise KeyError(f"Unknown reference segment {part!r} in {key}={ref!r}.")
                current = current[part]
                continue

            if not hasattr(current, part):
                raise KeyError(f"Unknown reference segment {part!r} in {key}={ref!r}.")

            current = getattr(current, part)

        if hasattr(current, "resolve_data_dir"):
            return current.resolve_data_dir()

        raise ValueError(
            f"{key}={ref!r} does not resolve to a stage path configuration."
        )

    def apply_trade_data_dir(self) -> Path:
        return self._resolve_stage_path_reference(
            self.apply.input.trade_data,
            key="apply.input.trade_data",
        )

    def apply_weights_path(self) -> Path:
        ref = self.apply.input.weights
        parts = [part.strip() for part in ref.split(".", 1)]
        if len(parts) != 2 or parts[0].lower() != "weights":
            raise ValueError(
                "apply.input.weights must be in the form 'weights.<product_name>', "
                f"got {ref!r}."
            )

        product_name = parts[1]
        product = self.weights.products.get(product_name)
        if product is None:
            raise KeyError(
                "Unknown weights product in apply.input.weights: "
                f"{product_name!r}. Define weights.products.{product_name} "
                "in configs/hs_sync.yaml."
            )

        filename = product.filename

        return self.weights_output_dir() / self._filename_with_ext(filename, "csv")

    def apply_output_path(self) -> Path:
        product_name = self.apply.input.output_product
        product = self.apply.products.get(product_name)
        if product is None:
            raise KeyError(
                "Missing required config: "
                f"apply.products.{product_name}. "
                "Define this product in configs/hs_sync.yaml."
            )

        filename = product.filename

        return self.apply_output_dir() / self._filename_with_ext(
            filename,
            self.apply.write.format,
        )

    def apply_audit_path(self) -> Path:
        return self.apply_artifact_output_dir() / self._filename_with_ext(
            self.apply.artifact.audit_filename,
        "csv",
    )

    def apply_integrity_audit_path(self) -> Path:
        return self.apply_artifact_output_dir() / self._filename_with_ext(
            self.apply.artifact.integrity_audit_filename,
            "csv",
        )

    def apply_artifact_output_dir(self) -> Path:
        return self.apply.artifact.resolve_output_dir()

    def _resolve_reference_block_dir(
        self,
        *,
        block: dict[str, Any],
        key: str,
    ) -> Path:
        source = require_str(
            block.get("source", "repo"),
            key=f"{key}.source",
        ).strip().lower()

        if source != "repo":
            raise ValueError(
                f"{key}.source must be 'repo', got {source!r}."
            )

        path = Path(
            require_str(
                block.get("path"),
                key=f"{key}.path",
            )
        )

        # Allow paths with or without the leading "references/".
        if path.parts and path.parts[0] == "references":
            path = Path(*path.parts[1:])

        return get_repo_references_dir() / path


    def comtrade_hs_correlation_root(self) -> Path:
        mapping_dir = self.coverage.mappings.resolve_dir()

        if mapping_dir.name != "normalized":
            raise ValueError(
                "Expected HS correlation mappings under a normalized/ directory, "
                f"got {mapping_dir}"
            )

        return mapping_dir.parent


    def reference_path(self, dotted_key: str) -> Path:
        parts = [part.strip() for part in dotted_key.split(".") if part.strip()]
        if not parts:
            raise ValueError("reference key must not be empty")

        current: Any = self.references
        traversed: list[str] = []

        for part in parts:
            traversed.append(part)
            if not isinstance(current, dict) or part not in current:
                raise KeyError(
                    "Missing required config block: references."
                    + ".".join(traversed)
                )
            current = current[part]

        if not isinstance(current, dict):
            raise TypeError(
                f"references.{dotted_key} must be a dictionary block with source/path keys."
            )

        return self._resolve_reference_block_dir(
            block=current,
            key=f"references.{dotted_key}",
        )


    def artifacts_output_dir(self) -> Path:
        return self.artifacts.resolve_output_dir()


    def decision_report_path(
        self,
        run_id: str,
    ) -> Path:
        if self.artifacts.filename is None:
            raise ValueError(
                "artifacts.filename is not configured."
            )

        filename = self._filename_with_ext(
            self.artifacts.filename,
            "md",
        )

        base_path = (
            self.artifacts_output_dir()
            / filename
        )

        if not self.artifacts.timestamp:
            return base_path

        return base_path.with_name(
            f"{base_path.stem}_{run_id}"
            f"{base_path.suffix}"
        )


    def decision_report_latest_path(
        self,
    ) -> Path | None:
        if (
            not self.artifacts.write_latest
            or self.artifacts.filename is None
        ):
            return None

        filename = self._filename_with_ext(
            self.artifacts.filename,
            "md",
        )

        base_path = (
            self.artifacts_output_dir()
            / filename
        )

        return base_path.with_name(
            f"{base_path.stem}_latest"
            f"{base_path.suffix}"
        )

    def comtrade_hs_correlation_raw_dir(self) -> Path:
        return self.comtrade_hs_correlation_root() / "raw"

    def comtrade_hs_correlation_normalized_dir(self) -> Path:
        return self.comtrade_hs_correlation_root() / "normalized"

    def workflow_enabled_products(self) -> dict[str, bool]:
        """Return enablement for products required by the HS Sync workflow."""
        equal_split_name = self.weights.input.equal_split_product
        complete_weights_name = self.weights.input.complete_mapping_product
        apply_output_name = self.apply.input.output_product

        equal_split_product = self.weights.products.get(equal_split_name)
        complete_weights_product = self.weights.products.get(
            complete_weights_name
        )
        apply_output_product = self.apply.products.get(apply_output_name)

        return {
            "coverage": self.coverage.enabled,
            "equal_split_allocation": bool(
                self.weights.enabled
                and equal_split_product is not None
                and equal_split_product.enabled
            ),
            "complete_mapping_weights": bool(
                self.weights.enabled
                and complete_weights_product is not None
                and complete_weights_product.enabled
            ),
            "hs_sync_apply": bool(
                self.apply.enabled
                and apply_output_product is not None
                and apply_output_product.enabled
            ),
        }