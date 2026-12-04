import pytest

from vacoda.config.pipeline import PipelineEngineConfig, PipelineScopeConfig
from vacoda.config.steps.hs_sync import HsSyncConfig, load_hs_sync_config


@pytest.fixture
def scope() -> PipelineScopeConfig:
    return PipelineScopeConfig(target_hs="H5", min_year=2017, max_year=2025)


@pytest.fixture
def engine() -> PipelineEngineConfig:
    return PipelineEngineConfig(name="duckdb", threads=8)


def test_coverage_product_filename_and_dependency(
    scope: PipelineScopeConfig,
    engine: PipelineEngineConfig,
) -> None:
    cfg = HsSyncConfig.from_yaml(scope=scope, engine=engine)

    assert cfg.product_filename("year_hs_counts") == "source_year_hs_counts"
    assert cfg.product_dependency("hs_system_overall_summary") == "year_hs_counts"


def test_coverage_product_enabled_and_write_flags(
    scope: PipelineScopeConfig,
    engine: PipelineEngineConfig,
) -> None:
    cfg = HsSyncConfig.from_yaml(scope=scope, engine=engine)

    assert cfg.is_product_enabled("year_hs_counts") is True
    assert cfg.product_write_enabled("year_hs_count_pivot") is False
    assert cfg.is_product_enabled("unknown_product") is False
    assert cfg.is_product_enabled("unknown_product", default=True) is True


def test_coverage_product_filename_raises_for_unknown_name(
    scope: PipelineScopeConfig,
    engine: PipelineEngineConfig,
) -> None:
    cfg = HsSyncConfig.from_yaml(scope=scope, engine=engine)

    with pytest.raises(KeyError, match="Unknown coverage product"):
        cfg.product_filename("does_not_exist")


def test_coverage_product_missing_filename_is_rejected(
    scope: PipelineScopeConfig,
    engine: PipelineEngineConfig,
) -> None:
    raw = load_hs_sync_config()
    raw["coverage"]["products"]["year_hs_counts"].pop("filename", None)

    with pytest.raises(TypeError, match="filename"):
        HsSyncConfig.from_dict(raw, scope=scope, engine=engine)