"""
vacoda.hs_sync.coverage
Functions for calculating and summarizing the coverage of the HS concordance.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import duckdb
import pandas as pd
import polars as pl
from vacoda.io.duckdb_scan import duckdb_scan_relation
from vacoda.utils.display import progress_bar
from vacoda.utils.logger import get_logger

logger = get_logger("HS_SYNC.COVERAGE")


# ======================================================================
# Helpers
# ======================================================================

def _quote_ident(name: str) -> str:
    """Quote a SQL identifier for DuckDB."""
    return '"' + name.replace('"', '""') + '"'


def _find_csv_files(data_dir: str | Path, pattern: str = "*.csv") -> list[Path]:
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    files = sorted(data_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} found in {data_dir}")

    return files


def _dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    """Serialize a DataFrame into an aligned GitHub-flavored markdown table."""
    def _sanitize(value: object) -> str:
        text = str(value)
        return text.replace("\n", " ").replace("|", r"\|")

    headers = [str(col) for col in df.columns]

    if not headers:
        return ""

    rows_data = [
        [_sanitize(value) for value in row]
        for row in df.itertuples(index=False, name=None)
    ]

    col_widths = [len(header) for header in headers]
    for row in rows_data:
        for idx, cell in enumerate(row):
            if idx < len(col_widths):
                col_widths[idx] = max(col_widths[idx], len(cell))

    header_row = "| " + " | ".join(
        header.ljust(col_widths[idx]) for idx, header in enumerate(headers)
    ) + " |"
    divider_row = "| " + " | ".join(
        "-" * col_widths[idx] for idx in range(len(headers))
    ) + " |"

    if not rows_data:
        return "\n".join([header_row, divider_row])

    rows: list[str] = []
    for row in rows_data:
        rows.append(
            "| " + " | ".join(
                cell.ljust(col_widths[idx]) for idx, cell in enumerate(row)
            ) + " |"
        )

    return "\n".join([header_row, divider_row, *rows])

def _format_compact_number(value: float) -> str:
    """Format large numbers compactly for human-readable reports."""
    value = float(value)

    abs_value = abs(value)

    if abs_value >= 1_000_000_000_000:
        return f"{value / 1_000_000_000_000:.2f}T"

    if abs_value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"

    if abs_value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"

    if abs_value >= 1_000:
        return f"{value / 1_000:.2f}K"

    return f"{value:.2f}"



def build_trade_source_pair_summary(
    *,
    data_dir: Path,
    pattern: str,
    input_format: str,
    engine: str,
    year_col: str,
    hs_col: str,
    cmd_col: str,
    value_col: str,
    min_year: int | None = None,
    threads: int = 16,
    show_progress: bool = True,
) -> pd.DataFrame:
    engine = engine.lower()

    if engine == "duckdb":
        return build_trade_source_pair_summary_duckdb(
            data_dir=data_dir,
            pattern=pattern,
            input_format=input_format,
            year_col=year_col,
            hs_col=hs_col,
            cmd_col=cmd_col,
            value_col=value_col,
            min_year=min_year,
            threads=threads,
        )

    if engine == "pandas":
        return build_trade_source_pair_summary_pandas(
            data_dir=data_dir,
            pattern=pattern,
            input_format=input_format,
            year_col=year_col,
            hs_col=hs_col,
            cmd_col=cmd_col,
            value_col=value_col,
            min_year=min_year,
            show_progress=show_progress,
        )

    raise ValueError(f"Unsupported HS-sync engine: {engine!r}")


    
def build_trade_source_pair_summary_pandas(
    *,
    data_dir: Path,
    pattern: str,
    input_format: str,
    year_col: str,
    hs_col: str,
    cmd_col: str,
    value_col: str,
    min_year: int | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:

    files = sorted(data_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No input files found in {rel_path(data_dir)} matching {pattern!r}"
        )

    if input_format != "csv":
        raise ValueError("Pandas source-pair summary currently supports only csv input.")

    parts: list[pd.DataFrame] = []

    for path in progress_bar(
        files,
        total=len(files),
        desc="HS-sync source pairs",
        unit="file",
        enabled=show_progress,
    ):
        df = pd.read_csv(
            path,
            usecols=[year_col, hs_col, cmd_col, value_col],
            dtype={
                year_col: "Int64",
                hs_col: "string",
                cmd_col: "string",
                value_col: "float64",
            },
        )

        if min_year is not None:
            df = df.loc[df[year_col] >= min_year]

        if df.empty:
            continue

        part = (
            df.groupby([hs_col, cmd_col], dropna=False, as_index=False)
            .agg(
                n_trade_rows=(cmd_col, "size"),
                first_year=(year_col, "min"),
                last_year=(year_col, "max"),
                trade_value_total=(value_col, "sum"),
            )
            .rename(
                columns={
                    hs_col: "source_hs",
                    cmd_col: "source_cmd",
                }
            )
        )

        parts.append(part)

    if not parts:
        return pd.DataFrame(
            columns=[
                "source_hs",
                "source_cmd",
                "n_trade_rows",
                "first_year",
                "last_year",
                "trade_value_total",
            ]
        )

    out = pd.concat(parts, ignore_index=True)

    out = (
        out.groupby(["source_hs", "source_cmd"], dropna=False, as_index=False)
        .agg(
            n_trade_rows=("n_trade_rows", "sum"),
            first_year=("first_year", "min"),
            last_year=("last_year", "max"),
            trade_value_total=("trade_value_total", "sum"),
        )
    )

    return out

def build_trade_source_pair_summary_duckdb(
    *,
    data_dir: Path,
    pattern: str,
    input_format: str,
    year_col: str,
    hs_col: str,
    cmd_col: str,
    value_col: str,
    min_year: int | None = None,
    threads: int = 16,
) -> pd.DataFrame:
    """
    Build compact source HS/code summary from staged or raw Comtrade trade files.

    pattern:
        File pattern, e.g. "*.parquet" or "*.csv".

    input_format:
        Reader format, e.g. "parquet" or "csv".
    """

    file_glob = str(data_dir / pattern)

    logger.info("Building source-pair summary with DuckDB.")
    logger.info("Input glob: %s", file_glob)
    logger.info("Input format: %s", input_format)
    logger.info("Threads: %s", threads)

    where_clause = ""
    if min_year is not None:
        where_clause = f'WHERE TRY_CAST(src."{year_col}" AS INTEGER) >= {int(min_year)}'

    scan = duckdb_scan_relation(
        path=file_glob,
        file_format=input_format,
        alias="src",
    )

    query = f"""
        SELECT
            CAST(src."{hs_col}" AS VARCHAR) AS source_hs,
            lpad(CAST(src."{cmd_col}" AS VARCHAR), 6, '0') AS source_cmd,
            COUNT(*) AS n_trade_rows,
            MIN(TRY_CAST(src."{year_col}" AS INTEGER)) AS first_year,
            MAX(TRY_CAST(src."{year_col}" AS INTEGER)) AS last_year,
            SUM(TRY_CAST(src."{value_col}" AS DOUBLE)) AS trade_value_total
        FROM {scan}
        {where_clause}
        GROUP BY
            source_hs,
            source_cmd
        ORDER BY
            source_hs,
            source_cmd
    """

    with duckdb.connect() as con:
        con.execute(f"PRAGMA threads={int(threads)}")
        out = con.execute(query).df()

    logger.info("Source-pair summary shape: %s", out.shape)

    return out



def summarize_hs_concordance_coverage(coverage: pd.DataFrame) -> dict:
    """
    Summarize the output of build_hs_concordance_coverage().
    """

    summary = {
        "n_source_pairs": len(coverage),
        "n_source_hs_systems": coverage["source_hs"].nunique(dropna=True),
        "source_hs_systems": sorted(coverage["source_hs"].dropna().unique().tolist()),
        "n_covered_pairs": int(coverage["has_mapping"].sum()),
        "n_missing_pairs": int((~coverage["has_mapping"]).sum()),
        "n_one_to_one": int((coverage["mapping_type"] == "one_to_one").sum()),
        "n_one_to_many": int((coverage["mapping_type"] == "one_to_many").sum()),
        "n_value_splits": int(coverage["produces_value_split"].sum()),
        "mapping_type_counts": coverage["mapping_type"].value_counts().to_dict(),
        "weight_sum_status_counts": coverage["weight_sum_status"].value_counts().to_dict(),
    }

    if "trade_value_total" in coverage.columns:
        total_value = coverage["trade_value_total"].sum()
        missing_value = coverage.loc[
            ~coverage["has_mapping"],
            "trade_value_total",
        ].sum()

        summary["trade_value_total"] = float(total_value)
        summary["trade_value_missing_mapping"] = float(missing_value)

        if total_value != 0:
            summary["share_trade_value_missing_mapping"] = float(
                missing_value / total_value
            )
        else:
            summary["share_trade_value_missing_mapping"] = None

    return summary

def build_mapping_coverage(
    trade_df: pd.DataFrame,
    concordance_df: pd.DataFrame,
    target_hs: str = "H5",
    hs_col: str = "ClassificationCode",
    cmd_col: str = "CmdCode",
    value_col: str = "PrimaryValue") -> pd.DataFrame:
    """
    Check which source HS/code pairs in the trade data can be mapped
    to the chosen target HS system.
    """

    source_pairs = (
        trade_df
        .groupby([hs_col, cmd_col], dropna=False, as_index=False)
        .agg(
            n_rows=(cmd_col, "size"),
            value_total=(value_col, "sum"),
        )
    )

    conc_target = concordance_df.loc[
        concordance_df["target_hs"] == target_hs
    ].copy()

    map_summary = (
        conc_target
        .groupby(["source_hs", "source_cmd"], dropna=False, as_index=False)
        .agg(
            n_target_codes=("target_cmd", "nunique"),
            weight_sum=("weight", "sum"),
        )
    )

    out = source_pairs.merge(
        map_summary,
        left_on=[hs_col, cmd_col],
        right_on=["source_hs", "source_cmd"],
        how="left",
    )

    out["has_mapping"] = out["n_target_codes"].notna()

    return out.sort_values(
        ["has_mapping", hs_col, "value_total"],
        ascending=[True, True, False],
    )

def build_trade_source_pair_summary_parquet_duckdb(
    *,
    data_dir: Path,
    pattern: str,
    year_col: str,
    hs_col: str,
    cmd_col: str,
    value_col: str,
    min_year: int | None = None,
    threads: int = 16,
) -> pd.DataFrame:
    file_glob = str(data_dir / pattern)

    logger.info("Building source-pair summary from Parquet with DuckDB.")
    logger.info("Input glob: %s", file_glob)
    logger.info("Threads: %s", threads)

    where_clause = ""
    if min_year is not None:
        where_clause = f'WHERE "{year_col}" >= {int(min_year)}'

    query = f"""
        SELECT
            CAST("{hs_col}" AS VARCHAR) AS source_hs,
            CAST("{cmd_col}" AS VARCHAR) AS source_cmd,
            COUNT(*) AS n_trade_rows,
            MIN(CAST("{year_col}" AS INTEGER)) AS first_year,
            MAX(CAST("{year_col}" AS INTEGER)) AS last_year,
            SUM(CAST("{value_col}" AS DOUBLE)) AS trade_value_total
        FROM read_parquet(
            '{file_glob}',
            union_by_name = true
        )
        {where_clause}
        GROUP BY
            source_hs,
            source_cmd
        ORDER BY
            source_hs,
            source_cmd
    """

    with duckdb.connect() as con:
        con.execute(f"PRAGMA threads={int(threads)}")
        out = con.execute(query).df()

    logger.info("Source-pair summary shape: %s", out.shape)

    return out


def add_reporter_year_shares(
    df: pd.DataFrame,
    *,
    reporter_col: str = "ReporterCode",
    year_col: str = "RefYear",
    value_col: str = "primary_value_total",
    weight_col: str = "netwgt_total",
    row_share_col: str = "share_rows_in_reporter_year",
) -> pd.DataFrame:
    """
    Add value and net-weight shares within each reporter-year.

    This enriches the reporter-year-classification table with:

    - share_value_in_reporter_year
    - share_netwgt_in_reporter_year

    Parameters
    ----------
    df:
        Reporter-year-classification coverage table.
    reporter_col:
        Reporter identifier column.
    year_col:
        Year column.
    value_col:
        Trade value column.
    weight_col:
        Net weight column.
    row_share_col:
        Existing row-share column. Kept unchanged if already present.

    Returns
    -------
    pd.DataFrame
        Copy of input dataframe with added share columns.
    """

    out = df.copy()

    group_cols = [reporter_col, year_col]

    if value_col in out.columns:
        total_value = out.groupby(group_cols)[value_col].transform("sum")
        out["share_value_in_reporter_year"] = out[value_col].where(
            total_value.ne(0), pd.NA
        ) / total_value.where(total_value.ne(0), pd.NA)

    if weight_col in out.columns:
        total_weight = out.groupby(group_cols)[weight_col].transform("sum")
        out["share_netwgt_in_reporter_year"] = out[weight_col].where(
            total_weight.ne(0), pd.NA
        ) / total_weight.where(total_weight.ne(0), pd.NA)

    if row_share_col not in out.columns and "n_rows" in out.columns:
        total_rows = out.groupby(group_cols)["n_rows"].transform("sum")
        out[row_share_col] = out["n_rows"] / total_rows

    return out

def build_reporter_hs_timeline(
    df: pd.DataFrame,
    *,
    reporter_col: str = "ReporterCode",
    reporter_iso_col: str = "ReporterISO",
    reporter_name_col: str = "ReporterDesc",
    year_col: str = "RefYear",
    classification_col: str = "ClassificationCode",
    dominance_metric: str = "share_rows_in_reporter_year",
) -> pd.DataFrame:
    """
    Build continuous HS-classification timelines per reporter.

    The function first selects the dominant classification for each
    reporter-year, then compresses consecutive years with the same
    classification into periods.

    Parameters
    ----------
    df:
        Reporter-year-classification coverage table.
    reporter_col:
        Reporter identifier column.
    reporter_iso_col:
        Reporter ISO column.
    reporter_name_col:
        Reporter name column.
    year_col:
        Year column.
    classification_col:
        HS classification system column, e.g. H0, H1, H2.
    dominance_metric:
        Column used to choose the dominant classification in a reporter-year.
        Usually one of:

        - share_rows_in_reporter_year
        - share_value_in_reporter_year
        - share_netwgt_in_reporter_year

    Returns
    -------
    pd.DataFrame
        Timeline table with one row per continuous classification period.
    """

    required = {
        reporter_col,
        reporter_iso_col,
        reporter_name_col,
        year_col,
        classification_col,
        dominance_metric,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    dominant = (
        df.sort_values(
            [reporter_col, year_col, dominance_metric],
            ascending=[True, True, False],
        )
        .drop_duplicates([reporter_col, year_col])
        .copy()
    )

    dominant = dominant.sort_values([reporter_col, year_col]).reset_index(drop=True)

    # Start a new period when reporter changes, classification changes,
    # or the years are not consecutive.
    dominant["_prev_reporter"] = dominant[reporter_col].shift()
    dominant["_prev_classification"] = dominant[classification_col].shift()
    dominant["_prev_year"] = dominant[year_col].shift()

    dominant["_new_period"] = (
        dominant[reporter_col].ne(dominant["_prev_reporter"])
        | dominant[classification_col].ne(dominant["_prev_classification"])
        | dominant[year_col].ne(dominant["_prev_year"] + 1)
    )

    dominant["_period_id"] = dominant["_new_period"].cumsum()

    timeline = (
        dominant.groupby(
            [
                reporter_col,
                reporter_iso_col,
                reporter_name_col,
                classification_col,
                "_period_id",
            ],
            dropna=False,
        )
        .agg(
            start_year=(year_col, "min"),
            end_year=(year_col, "max"),
            n_years=(year_col, "nunique"),
        )
        .reset_index()
        .drop(columns="_period_id")
        .sort_values([reporter_col, "start_year"])
        .reset_index(drop=True)
    )

    return timeline


def build_reporter_year_dominant_hs(
    df: pd.DataFrame,
    *,
    reporter_col: str = "ReporterCode",
    reporter_iso_col: str = "ReporterISO",
    reporter_name_col: str = "ReporterDesc",
    year_col: str = "RefYear",
    classification_col: str = "ClassificationCode",
    original_col: str = "IsOriginalClassification",
    rows_col: str = "n_rows",
    cmd_codes_col: str = "n_cmd_codes",
    flows_col: str = "n_flows",
    value_col: str = "primary_value_total",
    weight_col: str = "netwgt_total",
    row_share_col: str = "share_rows_in_reporter_year",
    dominance_metric: str = "share_rows_in_reporter_year",
) -> pd.DataFrame:
    """
    Build one-row-per-reporter-year table with the dominant HS classification.

    This table is useful as a decision layer before HS-sync.

    Parameters
    ----------
    df:
        Reporter-year-classification coverage table.
    dominance_metric:
        Column used to decide the dominant classification.
        Common choices:

        - share_rows_in_reporter_year
        - share_value_in_reporter_year
        - share_netwgt_in_reporter_year

    Returns
    -------
    pd.DataFrame
        Reporter-year decision table.
    """

    enriched = add_reporter_year_shares(
        df,
        reporter_col=reporter_col,
        year_col=year_col,
        value_col=value_col,
        weight_col=weight_col,
        row_share_col=row_share_col,
    )

    required = {
        reporter_col,
        reporter_iso_col,
        reporter_name_col,
        year_col,
        classification_col,
        rows_col,
        cmd_codes_col,
        flows_col,
        row_share_col,
        dominance_metric,
    }
    missing = required - set(enriched.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    group_cols = [reporter_col, year_col]

    totals = (
        enriched.groupby(group_cols, dropna=False)
        .agg(
            ReporterISO=(reporter_iso_col, "first"),
            ReporterDesc=(reporter_name_col, "first"),
            n_classifications=(classification_col, "nunique"),
            n_rows_total=(rows_col, "sum"),
            n_cmd_codes_total=(cmd_codes_col, "sum"),
            n_flows_total=(flows_col, "sum"),
            primary_value_total=(value_col, "sum")
            if value_col in enriched.columns
            else (rows_col, "size"),
            netwgt_total=(weight_col, "sum")
            if weight_col in enriched.columns
            else (rows_col, "size"),
        )
        .reset_index()
    )

    # Select dominant classification per reporter-year.
    dominant = (
        enriched.sort_values(
            [reporter_col, year_col, dominance_metric],
            ascending=[True, True, False],
        )
        .drop_duplicates(group_cols)
        .copy()
    )

    keep_cols = [
        reporter_col,
        year_col,
        classification_col,
        row_share_col,
        dominance_metric,
    ]

    optional_cols = [
        "share_value_in_reporter_year",
        "share_netwgt_in_reporter_year",
        original_col,
    ]

    keep_cols += [c for c in optional_cols if c in dominant.columns]
    keep_cols = list(dict.fromkeys(keep_cols))

    dominant = dominant[keep_cols].rename(
        columns={
            classification_col: "dominant_classification_code",
            row_share_col: "dominant_row_share",
            "share_value_in_reporter_year": "dominant_value_share",
            "share_netwgt_in_reporter_year": "dominant_netwgt_share",
            original_col: "dominant_is_original_classification",
        }
    )

    out = totals.merge(dominant, on=group_cols, how="left")

    out["mixed_hs"] = out["n_classifications"] > 1

    # Simple first-pass risk label.
    out["hs_sync_risk_level"] = "low"

    out.loc[out["mixed_hs"], "hs_sync_risk_level"] = "medium"

    if "dominant_row_share" in out.columns:
        out.loc[out["dominant_row_share"].lt(0.95), "hs_sync_risk_level"] = "high"

    if "dominant_is_original_classification" in out.columns:
        out.loc[
            out["dominant_is_original_classification"].eq(False),
            "hs_sync_risk_level",
        ] = "medium"

    out = out.sort_values([reporter_col, year_col]).reset_index(drop=True)

    return out


def build_hs_transition_events(
    df: pd.DataFrame,
    *,
    reporter_col: str = "ReporterCode",
    reporter_iso_col: str = "ReporterISO",
    reporter_name_col: str = "ReporterDesc",
    year_col: str = "RefYear",
    classification_col: str = "ClassificationCode",
    dominance_metric: str = "share_rows_in_reporter_year",
) -> pd.DataFrame:
    """
    Build table of HS classification transition events per reporter.

    The function first identifies the dominant classification for each
    reporter-year, then detects year-to-year changes.

    Parameters
    ----------
    df:
        Reporter-year-classification coverage table.
    dominance_metric:
        Column used to select dominant classification.

    Returns
    -------
    pd.DataFrame
        Transition-event table.
    """

    required = {
        reporter_col,
        reporter_iso_col,
        reporter_name_col,
        year_col,
        classification_col,
        dominance_metric,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    dominant = (
        df.sort_values(
            [reporter_col, year_col, dominance_metric],
            ascending=[True, True, False],
        )
        .drop_duplicates([reporter_col, year_col])
        .sort_values([reporter_col, year_col])
        .copy()
    )

    dominant["previous_year"] = dominant.groupby(reporter_col)[year_col].shift()
    dominant["previous_classification_code"] = dominant.groupby(reporter_col)[
        classification_col
    ].shift()

    dominant["year_gap"] = dominant[year_col] - dominant["previous_year"]

    transitions = dominant[
        dominant["previous_classification_code"].notna()
        & dominant[classification_col].ne(dominant["previous_classification_code"])
    ].copy()

    transitions = transitions.rename(
        columns={
            year_col: "transition_year",
            classification_col: "to_classification_code",
            "previous_classification_code": "from_classification_code",
        }
    )

    transitions = transitions[
        [
            reporter_col,
            reporter_iso_col,
            reporter_name_col,
            "previous_year",
            "transition_year",
            "year_gap",
            "from_classification_code",
            "to_classification_code",
        ]
    ]

    transitions = transitions.sort_values(
        [reporter_col, "transition_year"]
    ).reset_index(drop=True)

    return transitions

def build_mixed_classification_reporter_years(
    df: pd.DataFrame,
    *,
    reporter_col: str = "ReporterCode",
    reporter_iso_col: str = "ReporterISO",
    reporter_name_col: str = "ReporterDesc",
    year_col: str = "RefYear",
    classification_col: str = "ClassificationCode",
    rows_col: str = "n_rows",
    value_col: str = "primary_value_total",
    weight_col: str = "netwgt_total",
    row_share_col: str = "share_rows_in_reporter_year",
    dominance_metric: str = "share_rows_in_reporter_year",
) -> pd.DataFrame:
    """
    Build table of reporter-years that contain multiple HS classifications.

    This is useful for inspecting mixed-classification cases before HS-sync.

    Parameters
    ----------
    df:
        Reporter-year-classification coverage table.
    dominance_metric:
        Column used to identify the top classification in mixed years.

    Returns
    -------
    pd.DataFrame
        Mixed reporter-year diagnostic table.
    """

    enriched = add_reporter_year_shares(
        df,
        reporter_col=reporter_col,
        year_col=year_col,
        value_col=value_col,
        weight_col=weight_col,
        row_share_col=row_share_col,
    )

    required = {
        reporter_col,
        reporter_iso_col,
        reporter_name_col,
        year_col,
        classification_col,
        rows_col,
        row_share_col,
        dominance_metric,
    }
    missing = required - set(enriched.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    group_cols = [reporter_col, year_col]

    counts = (
        enriched.groupby(group_cols, dropna=False)
        .agg(
            ReporterISO=(reporter_iso_col, "first"),
            ReporterDesc=(reporter_name_col, "first"),
            n_classifications=(classification_col, "nunique"),
            n_rows_total=(rows_col, "sum"),
            primary_value_total=(value_col, "sum")
            if value_col in enriched.columns
            else (rows_col, "size"),
            netwgt_total=(weight_col, "sum")
            if weight_col in enriched.columns
            else (rows_col, "size"),
        )
        .reset_index()
    )

    mixed_keys = counts[counts["n_classifications"] > 1][group_cols]

    if mixed_keys.empty:
        return pd.DataFrame(
            columns=[
                reporter_col,
                "ReporterISO",
                "ReporterDesc",
                year_col,
                "n_classifications",
                "top_classification_code",
                "top_row_share",
                "top_value_share",
                "top_netwgt_share",
                "n_rows_total",
                "primary_value_total",
                "netwgt_total",
            ]
        )

    mixed_detail = enriched.merge(mixed_keys, on=group_cols, how="inner")

    top = (
        mixed_detail.sort_values(
            [reporter_col, year_col, dominance_metric],
            ascending=[True, True, False],
        )
        .drop_duplicates(group_cols)
        .copy()
    )

    keep_cols = [
        reporter_col,
        year_col,
        classification_col,
        row_share_col,
    ]

    optional_cols = [
        "share_value_in_reporter_year",
        "share_netwgt_in_reporter_year",
    ]

    keep_cols += [c for c in optional_cols if c in top.columns]
    keep_cols = list(dict.fromkeys(keep_cols))

    top = top[keep_cols].rename(
        columns={
            classification_col: "top_classification_code",
            row_share_col: "top_row_share",
            "share_value_in_reporter_year": "top_value_share",
            "share_netwgt_in_reporter_year": "top_netwgt_share",
        }
    )

    out = counts.merge(top, on=group_cols, how="inner")

    out = out[
        [
            reporter_col,
            "ReporterISO",
            "ReporterDesc",
            year_col,
            "n_classifications",
            "top_classification_code",
            "top_row_share",
            *([c for c in ["top_value_share", "top_netwgt_share"] if c in out.columns]),
            "n_rows_total",
            "primary_value_total",
            "netwgt_total",
        ]
    ]

    out = out.sort_values(
        [reporter_col, year_col]
    ).reset_index(drop=True)

    return out

def build_target_hs_mapping_interpretation_display_report(
    report: pd.DataFrame,
    *,
    output: str = "dataframe",
) -> pd.DataFrame | str:
    """
    Convert the raw target-HS interpretation report into a compact
    human-readable display table.

    This is meant for reports, slides, and quick inspection.
    """

    required = {
        "result_class",
        "n_source_hs_code_pairs",
        "share_source_hs_code_pairs_percent",
        "n_rows",
        "value_total",
        "share_rows_percent",
        "share_value_percent",
    }

    missing = required - set(report.columns)
    if missing:
        raise KeyError(
            f"Interpretation report is missing required columns: {sorted(missing)}. "
            f"Available columns: {list(report.columns)}"
        )

    meaning = {
        "Easy without weights": (
            "Already in target HS, 1:1, or deterministic aggregation"
        ),
        "Needs weights": (
            "Source code may split across multiple target HS codes"
        ),
        "Unsupported source HS": (
            "No correspondence file configured for this source HS revision"
        ),
        "Missing mapping": (
            "Source HS is supported, but no mapping exists for this code"
        ),
    }

    display = report.copy()

    display["Rows"] = display["n_rows"].map(lambda x: f"{int(x):,}")
    display["Source HS-code pairs"] = display["n_source_hs_code_pairs"].map(lambda x: f"{int(x):,}")
    display["Source-code share"] = display["share_source_hs_code_pairs_percent"].map(lambda x: f"{x:.2f}%")
    display["Row share"] = display["share_rows_percent"].map(lambda x: f"{x:.2f}%")
    display["Value"] = display["value_total"].map(_format_compact_number)
    display["Value share"] = display["share_value_percent"].map(lambda x: f"{x:.2f}%")
    display["Meaning"] = display["result_class"].map(meaning).fillna(
        display.get("interpretation", "")
    )

    display = display.rename(columns={"result_class": "Result class"})

    display_df = display[
        [
            "Result class",
            "Source HS-code pairs",
            "Source-code share",
            "Rows",
            "Row share",
            "Value",
            "Value share",
            "Meaning",
        ]
    ].reset_index(drop=True)

    output_normalized = output.strip().lower()
    if output_normalized == "dataframe":
        return display_df

    if output_normalized == "markdown":
        return _dataframe_to_markdown_table(display_df)

    raise ValueError(
        "Invalid output for build_target_h5_mapping_interpretation_display_report: "
        f"{output!r}. Expected 'dataframe' or 'markdown'."
    )

def _find_first_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    label: str,
) -> str:
    """
    Return the first existing column from candidates.

    This keeps the coverage functions robust against small differences in
    source-summary column naming.
    """
    for col in candidates:
        if col in df.columns:
            return col

    raise KeyError(
        f"Could not find {label} column. Tried: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def _normalize_cmd_code_series(series: pd.Series) -> pd.Series:
    """
    Normalize HS commodity codes to six-character strings where possible.

    Handles values read as int/float/string, e.g.:
        440110      -> '440110'
        440110.0    -> '440110'
        '010121'    -> '010121'
    """
    out = series.astype("string").str.strip()

    # Remove trailing .0 from numeric-looking strings.
    out = out.str.replace(r"\.0$", "", regex=True)

    # Keep missing values as missing.
    out = out.mask(out.isin(["", "nan", "None", "<NA>"]))

    # Pad purely numeric codes up to 6 digits.
    is_numeric = out.str.match(r"^[0-9]+$", na=False)
    out = out.where(~is_numeric, out.str.zfill(6))

    return out


def _prepare_mapping_table(
    mapping_df: pd.DataFrame,
    *,
    source_hs: str,
    target_hs: str,
    mapping_columns: dict[str, str],
) -> pd.DataFrame:
    """
    Normalize one Harvard correlation-group mapping file.

    Expected logical columns:
        source_cmd
        target_cmd
        relationship
        adjustment
        group_id
    """

    source_cmd_col = mapping_columns["source_cmd"]
    target_cmd_col = mapping_columns["target_cmd"]
    relationship_col = mapping_columns["relationship"]
    adjustment_col = mapping_columns["adjustment"]
    group_id_col = mapping_columns["group_id"]

    required = [
        source_cmd_col,
        target_cmd_col,
        relationship_col,
        adjustment_col,
        group_id_col,
    ]

    missing = [col for col in required if col not in mapping_df.columns]
    if missing:
        raise KeyError(
            "Mapping table is missing required columns: "
            f"{missing}. Available columns: {list(mapping_df.columns)}"
        )

    out = mapping_df[
        [
            source_cmd_col,
            target_cmd_col,
            relationship_col,
            adjustment_col,
            group_id_col,
        ]
    ].copy()

    out = out.rename(
        columns={
            source_cmd_col: "source_cmd",
            target_cmd_col: "target_cmd",
            relationship_col: "relationship",
            adjustment_col: "adjustment",
            group_id_col: "group_id",
        }
    )

    out["source_hs"] = source_hs
    out["target_hs"] = target_hs
    out["source_cmd"] = _normalize_cmd_code_series(out["source_cmd"])
    out["target_cmd"] = _normalize_cmd_code_series(out["target_cmd"])
    out["relationship"] = out["relationship"].astype("string").str.strip()

    return out


def build_target_hs_source_code_coverage(
    coverage: pd.DataFrame,
) -> pd.DataFrame:
    """
    Collapse detailed source→target mapping coverage to one row per
    source HS/code pair.

    This is the decision-level table for the target-HS audit.

    It avoids double-counting n_rows/value_total when one source code maps to
    multiple target codes.
    """

    required = {
        "source_hs",
        "source_cmd",
        "target_hs",
        "target_cmd",
        "relationship",
        "mapping_category",
        "conversion_need",
        "first_year",
        "last_year",
        "n_rows",
        "value_total",
    }

    missing = required - set(coverage.columns)
    if missing:
        raise KeyError(
            f"Coverage table is missing required columns: {sorted(missing)}. "
            f"Available columns: {list(coverage.columns)}"
        )

    base_cols = [
        "source_hs",
        "source_cmd",
    ]

    # One source_hs/source_cmd has the same n_rows/value_total repeated
    # across target candidates after the source→target merge.
    # Therefore use first() for row/value metrics, not sum().
    out = (
        coverage.groupby(base_cols, dropna=False)
        .agg(
            first_year=("first_year", "min"),
            last_year=("last_year", "max"),
            target_hs=("target_hs", "first"),
            n_rows=("n_rows", "first"),
            value_total=("value_total", "first"),
            n_target_codes=("target_cmd", lambda x: x.dropna().nunique()),
            target_codes=(
                "target_cmd",
                lambda x: sorted(set(x.dropna().astype(str))),
            ),
            relationship_original=(
                "relationship",
                lambda x: sorted(set(x.dropna().astype(str))),
            ),
            group_ids=(
                "group_id",
                lambda x: sorted(set(x.dropna().astype(str)))
                if "group_id" in coverage.columns
                else [],
            ),
        )
        .reset_index()
    )

    out["target_codes"] = out["target_codes"].map(
        lambda values: ";".join(values)
    )

    out["relationship_original"] = out["relationship_original"].map(
        lambda values: ";".join(values)
    )

    out["group_ids"] = out["group_ids"].map(
        lambda values: ";".join(values)
    )

    # Compute actual mapping category in our configured direction:
    # source_cmd → target_cmd.
    out["actual_mapping_category"] = "missing_mapping"

    already_target = out["source_hs"].eq(out["target_hs"])

    unsupported = coverage.groupby(base_cols, dropna=False)["mapping_category"].first()
    unsupported = unsupported.reset_index()

    out = out.merge(
        unsupported.rename(columns={"mapping_category": "_raw_mapping_category"}),
        on=base_cols,
        how="left",
    )

    out.loc[already_target, "actual_mapping_category"] = "already_target"

    out.loc[
        out["_raw_mapping_category"].eq("unsupported_source_hs"),
        "actual_mapping_category",
    ] = "unsupported_source_hs"

    out.loc[
        out["_raw_mapping_category"].eq("missing_mapping"),
        "actual_mapping_category",
    ] = "missing_mapping"

    mapped = (
        ~already_target
        & ~out["_raw_mapping_category"].isin(
            ["unsupported_source_hs", "missing_mapping"]
        )
    )

    out.loc[
        mapped & out["n_target_codes"].eq(1),
        "actual_mapping_category"] = "actual_to_single_target"

    out.loc[
    mapped & out["n_target_codes"].gt(1),
    "actual_mapping_category"] = "actual_to_multiple_targets"

    # Cleaner category names for interpretation.
    # We cannot fully distinguish actual_1_to_1 from actual_n_to_1 at this
    # source-code level without sources-per-target. For the decision question,
    # both are deterministic and easy. The important distinction is whether
    # one source code maps to one or multiple target codes.
    out["conversion_need"] = "other"

    out.loc[
        out["actual_mapping_category"].isin(
            ["already_target", "actual_to_single_target"]
        ),
        "conversion_need",
    ] = "easy_without_weights"

    out.loc[
        out["actual_mapping_category"].eq("actual_to_multiple_targets"),
        "conversion_need",
    ] = "needs_weights"

    out.loc[
        out["actual_mapping_category"].eq("missing_mapping"),
        "conversion_need",
    ] = "missing"

    out.loc[
        out["actual_mapping_category"].eq("unsupported_source_hs"),
        "conversion_need",
    ] = "unsupported_source_hs"

    out["is_simple_without_weights"] = out["conversion_need"].eq(
        "easy_without_weights"
    )
    out["requires_weights"] = out["conversion_need"].eq("needs_weights")

    out = out.drop(columns=["_raw_mapping_category"])

    ordered_cols = [
        "first_year",
        "last_year",
        "source_hs",
        "source_cmd",
        "target_hs",
        "n_target_codes",
        "target_codes",
        "relationship_original",
        "actual_mapping_category",
        "conversion_need",
        "is_simple_without_weights",
        "requires_weights",
        "group_ids",
        "n_rows",
        "value_total",
    ]

    existing = [col for col in ordered_cols if col in out.columns]
    other = [col for col in out.columns if col not in existing]

    return out[existing + other].sort_values(
        ["conversion_need", "source_hs", "value_total"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

def build_target_hs_mapping_coverage(
    *,
    source_summary: pd.DataFrame,
    mappings: dict[str, pd.DataFrame],
    target_hs: str,
    mapping_columns: dict[str, str],
    easy_without_weights: list[str],
    needs_weights: list[str],
    missing_categories: list[str],
) -> pd.DataFrame:
    """
    Build target-H5 mapping coverage from source trade summary and mapping files.

    This answers:
        How many records / how much value can be converted to target H5
        without optimized conversion weights?

    Classification logic:
        - source_hs == target_hs:
            already_target, easy_without_weights

        - source_hs has direct mapping file and mapping exists:
            relationship from mapping table, e.g. 1:1, n:1, 1:n, n:n

        - source_hs has direct mapping file but source_cmd not found:
            missing_mapping

        - source_hs has no configured mapping file and is not target_hs:
            unsupported_source_hs

    For target H5, expected mapping keys are typically:
        H4_to_H5
        H6_to_H5
    """

    target_hs = target_hs.strip().upper()

    first_year_col = _find_first_existing_column(
    source_summary,
    ["first_year", "year", "RefYear", "refYear"],
    label="first year",
    )

    last_year_col = _find_first_existing_column(
    source_summary,
    ["last_year", "year", "RefYear", "refYear"],
    label="last year",
    )

    hs_col = _find_first_existing_column(
        source_summary,
        ["source_hs", "hs", "ClassificationCode", "classificationCode"],
        label="HS/source HS",
    )

    cmd_col = _find_first_existing_column(
        source_summary,
        ["source_cmd", "cmd", "CmdCode", "cmdCode"],
        label="commodity/source command code",
    )

    rows_col = _find_first_existing_column(
        source_summary,
        ["n_trade_rows", "n_rows", "rows", "row_count", "count"],
        label="row count",
    )

    value_col = _find_first_existing_column(
        source_summary,
        [
        "trade_value_total",
        "value_total",
        "primary_value_total",
        "PrimaryValue",
        "primaryValue",
    ],
    label="value total",
    )
    
    trade = source_summary.copy()

    trade = trade.rename(
        columns={
            first_year_col: "first_year",
            last_year_col: "last_year",
            hs_col: "source_hs",
            cmd_col: "source_cmd",
            rows_col: "n_rows",
            value_col: "value_total",
        }
    )

    trade["source_hs"] = trade["source_hs"].astype("string").str.strip().str.upper()
    trade["source_cmd"] = _normalize_cmd_code_series(trade["source_cmd"])
    trade["first_year"] = pd.to_numeric(trade["first_year"], errors="coerce",).astype("Int64")
    trade["last_year"] = pd.to_numeric(trade["last_year"], errors="coerce",).astype("Int64")
    trade["n_rows"] = pd.to_numeric(trade["n_rows"], errors="coerce").fillna(0).astype("int64")
    trade["value_total"] = pd.to_numeric(
        trade["value_total"],
        errors="coerce",
    ).fillna(0.0)

    prepared_mappings: list[pd.DataFrame] = []

    for mapping_name, mapping_df in mappings.items():
        # Expected names like H4_to_H5, H6_to_H5.
        parts = mapping_name.upper().split("_TO_")

        if len(parts) != 2:
            raise ValueError(
                "Mapping file key must look like 'H4_to_H5' or 'H6_to_H5'. "
                f"Got: {mapping_name}"
            )

        source_hs, mapping_target_hs = parts

        if mapping_target_hs != target_hs:
            raise ValueError(
                f"Mapping {mapping_name} points to {mapping_target_hs}, "
                f"but target_hs is {target_hs}."
            )

        prepared_mappings.append(
            _prepare_mapping_table(
                mapping_df,
                source_hs=source_hs,
                target_hs=mapping_target_hs,
                mapping_columns=mapping_columns,
            )
        )

    if prepared_mappings:
        mapping_all = pd.concat(prepared_mappings, ignore_index=True)
    else:
        mapping_all = pd.DataFrame(
            columns=[
                "source_cmd",
                "target_cmd",
                "relationship",
                "adjustment",
                "group_id",
                "source_hs",
                "target_hs",
            ]
        )

    # One source code can map to multiple target codes.
    # For coverage classification, keep relationship-level rows.
    coverage = trade.merge(
        mapping_all,
        on=["source_hs", "source_cmd"],
        how="left",
        validate="many_to_many",
    )

    configured_source_hs = set(mapping_all["source_hs"].dropna().unique())

    coverage["mapping_category"] = coverage["relationship"].astype("string")
    coverage["target_hs"] = target_hs

    already_target = coverage["source_hs"] == target_hs
    has_mapping = coverage["relationship"].notna()
    source_supported = coverage["source_hs"].isin(configured_source_hs)

    coverage.loc[already_target, "mapping_category"] = "already_target"

    coverage.loc[
        (~already_target) & source_supported & (~has_mapping),
        "mapping_category",
    ] = "missing_mapping"

    coverage.loc[
        (~already_target) & (~source_supported),
        "mapping_category",
    ] = "unsupported_source_hs"

    easy_set = set(easy_without_weights)
    needs_set = set(needs_weights)
    missing_set = set(missing_categories)

    coverage["conversion_need"] = "other"

    coverage.loc[
        coverage["mapping_category"].isin(easy_set),
        "conversion_need",
    ] = "easy_without_weights"

    coverage.loc[
        coverage["mapping_category"].isin(needs_set),
        "conversion_need",
    ] = "needs_weights"

    coverage.loc[
        coverage["mapping_category"].isin(missing_set),
        "conversion_need",
    ] = "missing"

    coverage.loc[
        coverage["mapping_category"] == "unsupported_source_hs",
        "conversion_need",
    ] = "unsupported_source_hs"

    # Determine allocation requirements from actual source-to-target
    # cardinality, rather than relying solely on UNSD relationship labels.
    #
    # An n:n relationship can still have only one target for a particular
    # source code. In that case, conversion is deterministic.

    n_targets = (
        coverage.groupby(
            ["source_hs", "source_cmd"],
            dropna=False,
        )["target_cmd"]
        .transform("nunique")
    )

    mapped = (
        coverage["relationship"].notna()
        & coverage["source_hs"].ne(target_hs)
    ).fillna(False)

    coverage.loc[
        mapped & n_targets.eq(1),
        "conversion_need",
    ] = "easy_without_weights"

    coverage.loc[
        mapped & n_targets.gt(1),
        "conversion_need",
    ] = "needs_weights"


    # For already target rows, target_cmd is the source code.
    coverage.loc[already_target, "target_cmd"] = coverage.loc[
        already_target,
        "source_cmd",
    ]

    coverage["target_cmd"] = _normalize_cmd_code_series(coverage["target_cmd"])

    # Indicator useful for summaries.
    coverage["is_simple_without_weights"] = (
        coverage["conversion_need"] == "easy_without_weights"
    )

    coverage["requires_weights"] = coverage["conversion_need"] == "needs_weights"

    ordered_cols = [
    "first_year",
    "last_year",
    "source_hs",
    "source_cmd",
    "target_hs",
    "target_cmd",
    "relationship",
    "mapping_category",
    "conversion_need",
    "is_simple_without_weights",
    "requires_weights",
    "group_id",
    "adjustment",
    "n_rows",
    "value_total",
]

    existing_cols = [col for col in ordered_cols if col in coverage.columns]
    other_cols = [col for col in coverage.columns if col not in existing_cols]

    return coverage[existing_cols + other_cols].reset_index(drop=True)


def summarize_target_hs_mapping_coverage(
    coverage: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize target-HS mapping coverage by conversion need and category.
    """

    total_rows = coverage["n_rows"].sum()
    total_value = coverage["value_total"].sum()

    group_cols = [
        "conversion_need",
        "mapping_category",
        "source_hs",
    ]

    summary = (
        coverage.groupby(group_cols, dropna=False)
        .agg(
            n_source_codes=("source_cmd", "nunique"),
            n_target_codes=("target_cmd", "nunique"),
            n_rows=("n_rows", "sum"),
            value_total=("value_total", "sum"),
        )
        .reset_index()
    )

    summary["share_rows"] = 0.0
    summary["share_value"] = 0.0

    if total_rows:
        summary["share_rows"] = summary["n_rows"] / total_rows

    if total_value:
        summary["share_value"] = summary["value_total"] / total_value

    summary = summary.sort_values(
        ["conversion_need", "mapping_category", "source_hs"],
    ).reset_index(drop=True)

    return summary


def get_target_hs_missing_mappings(
    coverage: pd.DataFrame,
    *,
    top_n: int | None = 50,
) -> pd.DataFrame:
    """
    Return missing/unsupported source HS-code combinations by value.

    This is useful for answering:
        Which codes block deterministic conversion to target HS?
    """

    missing = coverage[
        coverage["conversion_need"].isin(
            ["missing", "unsupported_source_hs"]
        )
    ].copy()

    if missing.empty:
        return missing

    group_cols = [
        "source_hs",
        "source_cmd",
        "mapping_category",
        "conversion_need",
    ]

    out = (
        missing.groupby(group_cols, dropna=False)
        .agg(
            first_year=("first_year", "min"),
            last_year=("last_year", "max"),
            n_rows=("n_rows", "sum"),
            value_total=("value_total", "sum"),
        )
        .reset_index()
        .sort_values("value_total", ascending=False)
        .reset_index(drop=True)
    )

    if top_n is not None:
        out = out.head(int(top_n))

    return out

def build_hs_concordance_coverage_from_source_summary(
    source_summary: pd.DataFrame,
    concordance_df: pd.DataFrame,
    target_hs: str = "H5",
    weight_col: str = "weight",
    weight_sum_tolerance: float = 0.001,
) -> pd.DataFrame:
    return build_hs_concordance_coverage(
        source_summary=source_summary,
        concordance_df=concordance_df,
        target_hs=target_hs,
        weight_col=weight_col,
        weight_sum_tolerance=weight_sum_tolerance,
    )


def get_one_to_many_hs_mappings(
    coverage: pd.DataFrame,
    *,
    only_value_splits: bool = False,
    top_n: int | None = None,
) -> pd.DataFrame:
    """
    Return source HS/code pairs that map to more than one target code.

    Parameters
    ----------
    coverage:
        Output of build_hs_concordance_coverage().

    only_value_splits:
        If True, keep only mappings where the source value would be split
        across multiple target codes.

    top_n:
        Optional number of rows to return, sorted by trade value.

    Returns
    -------
    pd.DataFrame
        Filtered one-to-many mapping diagnostics.
    """

    required_cols = {
        "mapping_type",
        "produces_value_split",
        "trade_value_total",
        "n_target_codes",
    }

    missing = required_cols - set(coverage.columns)
    if missing:
        raise ValueError(
            f"coverage is missing required columns: {sorted(missing)}"
        )

    out = coverage.loc[
        coverage["mapping_type"].eq("one_to_many")
    ].copy()

    if only_value_splits:
        out = out.loc[out["produces_value_split"]].copy()

    out = out.sort_values(
        ["trade_value_total", "n_target_codes"],
        ascending=[False, False],
    ).reset_index(drop=True)

    if top_n is not None:
        out = out.head(top_n)

    return out

def build_hs_concordance_coverage_from_source_summary_deprecated(
    source_summary: pd.DataFrame,
    concordance_df: pd.DataFrame,
    target_hs: str = "H5",
    weight_col: str = "weight",
    weight_sum_tolerance: float = 0.001,
) -> pd.DataFrame:
    """
    Build HS concordance coverage diagnostics from a compact source-pair summary.

    source_summary must contain:
        source_hs
        source_cmd
        n_trade_rows
        first_year
        last_year
        trade_value_total
    """

    required_source_cols = {
        "source_hs",
        "source_cmd",
        "n_trade_rows",
        "first_year",
        "last_year",
        "trade_value_total",
    }

    missing_source = required_source_cols - set(source_summary.columns)
    if missing_source:
        raise ValueError(
            f"source_summary missing required columns: {sorted(missing_source)}"
        )

    required_concordance_cols = {
        "source_hs",
        "source_cmd",
        "target_hs",
        "target_cmd",
        weight_col,
    }

    missing_concordance = required_concordance_cols - set(concordance_df.columns)
    if missing_concordance:
        raise ValueError(
            "concordance_df missing required columns: "
            f"{sorted(missing_concordance)}"
        )

    src = source_summary.copy()
    src["source_hs"] = src["source_hs"].astype("string")
    src["source_cmd"] = src["source_cmd"].astype("string")

    conc = concordance_df.copy()
    conc["source_hs"] = conc["source_hs"].astype("string")
    conc["source_cmd"] = conc["source_cmd"].astype("string")
    conc["target_hs"] = conc["target_hs"].astype("string")
    conc["target_cmd"] = conc["target_cmd"].astype("string")
    conc[weight_col] = pd.to_numeric(conc[weight_col], errors="coerce")

    conc_target = conc.loc[conc["target_hs"] == target_hs].copy()

    mapping_summary = (
        conc_target.groupby(["source_hs", "source_cmd"], dropna=False, as_index=False)
        .agg(
            n_mapping_rows=("target_cmd", "size"),
            n_target_codes=("target_cmd", "nunique"),
            target_codes=("target_cmd", lambda x: sorted(set(x.dropna()))),
            weight_sum=(weight_col, "sum"),
            min_weight=(weight_col, "min"),
            max_weight=(weight_col, "max"),
        )
    )

    out = src.merge(
        mapping_summary,
        on=["source_hs", "source_cmd"],
        how="left",
    )

    out["has_mapping"] = out["n_mapping_rows"].notna()

    out["n_mapping_rows"] = out["n_mapping_rows"].fillna(0).astype("int64")
    out["n_target_codes"] = out["n_target_codes"].fillna(0).astype("int64")

    out["is_already_target_hs"] = out["source_hs"].eq(target_hs)

    out["mapping_type"] = "missing"

    out.loc[
        out["is_already_target_hs"],
        "mapping_type",
    ] = "already_target"

    out.loc[
        out["has_mapping"] & (out["n_target_codes"] == 1),
        "mapping_type",
    ] = "one_to_one"

    out.loc[
        out["has_mapping"] & (out["n_target_codes"] > 1),
        "mapping_type",
    ] = "one_to_many"

    out["produces_value_split"] = (
        out["has_mapping"]
        & (out["n_target_codes"] > 1)
        & out["min_weight"].notna()
        & out["max_weight"].notna()
        & (out["min_weight"] < 1.0)
    )

    lower = 1.0 - weight_sum_tolerance
    upper = 1.0 + weight_sum_tolerance

    out["weight_sum_status"] = "not_applicable"

    out.loc[
        out["has_mapping"],
        "weight_sum_status",
    ] = "check"

    out.loc[
        out["has_mapping"] & out["weight_sum"].between(lower, upper),
        "weight_sum_status",
    ] = "ok_approx_1"

    out.loc[
        out["has_mapping"] & ~out["weight_sum"].between(lower, upper),
        "weight_sum_status",
    ] = "not_1"

    out = out.sort_values(
        ["has_mapping", "source_hs", "trade_value_total", "source_cmd"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)

    return out

def get_missing_hs_mappings(
    coverage: pd.DataFrame,
    top_n: int | None = 50,
) -> pd.DataFrame:
    """
    Return source HS/code pairs that appear in the trade data
    but have no concordance into the target HS system.
    """

    missing = coverage.loc[~coverage["has_mapping"]].copy()

    missing = missing.sort_values(
        ["trade_value_total", "n_trade_rows"],
        ascending=[False, False],
    )

    if top_n is not None:
        missing = missing.head(top_n)

    return missing

def build_target_hs_mapping_interpretation_report(
    source_code_coverage: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a concise interpretation report from source-code-level coverage.

    This report is based on one row per source HS/code pair, so rows/value are
    not double-counted when one source code maps to multiple targets.
    """

    required = {
        "conversion_need",
        "source_hs",
        "source_cmd",
        "n_rows",
        "value_total",
    }

    missing = required - set(source_code_coverage.columns)
    if missing:
        raise KeyError(
            f"Source-code coverage table is missing required columns: "
            f"{sorted(missing)}. Available columns: "
            f"{list(source_code_coverage.columns)}"
        )

    total_rows = source_code_coverage["n_rows"].sum()
    total_value = source_code_coverage["value_total"].sum()

    total_source_hs_code_pairs = (
        source_code_coverage[["source_hs", "source_cmd"]]
        .drop_duplicates()
        .shape[0]
    )

    class_map = {
        "easy_without_weights": {
            "result_class": "Easy without weights",
            "interpretation": "Already in target HS, 1:1, or deterministic aggregation",
            "sort_order": 1,
        },
        "needs_weights": {
            "result_class": "Needs weights",
            "interpretation": "Source code may split across multiple target HS codes",
            "sort_order": 2,
        },
        "unsupported_source_hs": {
            "result_class": "Unsupported source HS",
            "interpretation": "No correspondence file configured for this source HS revision",
            "sort_order": 3,
        },
        "missing": {
            "result_class": "Missing mapping",
            "interpretation": "Source HS is supported, but no mapping exists for this code",
            "sort_order": 4,
        },
    }


    rows: list[dict[str, object]] = []

    for conversion_need, group in source_code_coverage.groupby(
        "conversion_need",
        dropna=False,
    ):
        key = str(conversion_need)

        meta = class_map.get(
            key,
            {
                "result_class": key,
                "interpretation": "Other mapping category",
                "sort_order": 99,
            },
        )

        n_rows = int(group["n_rows"].sum())
        value_total = float(group["value_total"].sum())

        n_source_hs_code_pairs = (
            group[["source_hs", "source_cmd"]]
            .drop_duplicates()
            .shape[0]
        )

        share_source_hs_code_pairs = (
            n_source_hs_code_pairs / total_source_hs_code_pairs
            if total_source_hs_code_pairs
            else 0.0
        )

        n_source_codes = group["source_cmd"].nunique()
        n_source_hs = group["source_hs"].nunique()

        share_rows = n_rows / total_rows if total_rows else 0.0
        share_value = value_total / total_value if total_value else 0.0

        rows.append(
            {
                "result_class": meta["result_class"],
                "conversion_need": key,
                "n_source_hs_code_pairs": int(n_source_hs_code_pairs),
                "share_source_hs_code_pairs": share_source_hs_code_pairs,
                "share_source_hs_code_pairs_percent": (
                    share_source_hs_code_pairs * 100
                ),
                "n_source_codes": int(n_source_codes),
                "n_source_hs": int(n_source_hs),
                "n_rows": n_rows,
                "value_total": value_total,
                "share_rows": share_rows,
                "share_value": share_value,
                "share_rows_percent": share_rows * 100,
                "share_value_percent": share_value * 100,
                "interpretation": meta["interpretation"],
                "sort_order": meta["sort_order"],
            }
        )

    report = pd.DataFrame(rows)

    return (
        report.sort_values("sort_order")
        .drop(columns=["sort_order"])
        .reset_index(drop=True)
    )
    
def build_hs_concordance_coverage(
    source_summary: pd.DataFrame,
    concordance_df: pd.DataFrame,
    target_hs: str = "H5",
    weight_col: str = "weight",
    weight_sum_tolerance: float = 0.001) -> pd.DataFrame:
    """
    Build HS concordance coverage diagnostics from a compact source-pair summary.

    Expected source_summary columns:
        source_hs
        source_cmd
        n_trade_rows
        first_year
        last_year
        trade_value_total

    Expected concordance_df columns:
        source_hs
        source_cmd
        target_hs
        target_cmd
        weight
    """

    required_source_cols = {
        "source_hs",
        "source_cmd",
        "n_trade_rows",
        "first_year",
        "last_year",
        "trade_value_total",
    }

    missing_source = required_source_cols - set(source_summary.columns)
    if missing_source:
        raise ValueError(
            f"source_summary missing required columns: {sorted(missing_source)}"
        )

    required_concordance_cols = {
        "source_hs",
        "source_cmd",
        "target_hs",
        "target_cmd",
        weight_col,
    }

    missing_concordance = required_concordance_cols - set(concordance_df.columns)
    if missing_concordance:
        raise ValueError(
            "concordance_df missing required columns: "
            f"{sorted(missing_concordance)}"
        )

    src = source_summary.copy()
    src["source_hs"] = src["source_hs"].astype("string")
    src["source_cmd"] = src["source_cmd"].astype("string")

    conc = concordance_df.copy()
    conc["source_hs"] = conc["source_hs"].astype("string")
    conc["source_cmd"] = conc["source_cmd"].astype("string")
    conc["target_hs"] = conc["target_hs"].astype("string")
    conc["target_cmd"] = conc["target_cmd"].astype("string")
    conc[weight_col] = pd.to_numeric(conc[weight_col], errors="coerce")

    conc_target = conc.loc[conc["target_hs"] == target_hs].copy()

    mapping_summary = (
        conc_target.groupby(["source_hs", "source_cmd"], dropna=False, as_index=False)
        .agg(
            n_mapping_rows=("target_cmd", "size"),
            n_target_codes=("target_cmd", "nunique"),
            target_codes=("target_cmd", lambda x: sorted(set(x.dropna()))),
            weight_sum=(weight_col, "sum"),
            min_weight=(weight_col, "min"),
            max_weight=(weight_col, "max"),
        )
    )

    out = src.merge(
        mapping_summary,
        on=["source_hs", "source_cmd"],
        how="left",
    )

    out["has_mapping"] = out["n_mapping_rows"].notna()

    out["n_mapping_rows"] = out["n_mapping_rows"].fillna(0).astype("int64")
    out["n_target_codes"] = out["n_target_codes"].fillna(0).astype("int64")

    out["is_already_target_hs"] = out["source_hs"].eq(target_hs)

    out["mapping_type"] = "missing"

    out.loc[
        out["is_already_target_hs"],
        "mapping_type",
    ] = "already_target"

    out.loc[
        out["has_mapping"] & (out["n_target_codes"] == 1),
        "mapping_type",
    ] = "one_to_one"

    out.loc[
        out["has_mapping"] & (out["n_target_codes"] > 1),
        "mapping_type",
    ] = "one_to_many"

    out["produces_value_split"] = (
        out["has_mapping"]
        & (out["n_target_codes"] > 1)
        & out["min_weight"].notna()
        & out["max_weight"].notna()
        & (out["min_weight"] < 1.0)
    )

    lower = 1.0 - weight_sum_tolerance
    upper = 1.0 + weight_sum_tolerance

    out["weight_sum_status"] = "not_applicable"

    out.loc[
        out["has_mapping"],
        "weight_sum_status",
    ] = "check"

    out.loc[
        out["has_mapping"] & out["weight_sum"].between(lower, upper),
        "weight_sum_status",
    ] = "ok_approx_1"

    out.loc[
        out["has_mapping"] & ~out["weight_sum"].between(lower, upper),
        "weight_sum_status",
    ] = "not_1"

    out = out.sort_values(
        ["has_mapping", "source_hs", "trade_value_total", "source_cmd"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)

    return out

def add_cmd4(
    df: pd.DataFrame,
    *,
    cmd_col: str = "CmdCode",
    output_col: str = "cmd4",
) -> pd.DataFrame:
    """
    Add a 4-digit HS heading column from a commodity code column.
    """
    out = df.copy()

    out[output_col] = (
        out[cmd_col]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
        .str[:4]
    )

    return out



def build_year_hs_cmd4_coverage_duckdb(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    cmd_col: str = "CmdCode",
    threads: int = 16) -> pd.DataFrame:
    """
    Build year × HS classification × HS4 commodity-family coverage using DuckDB.

    Output level:
        year × ClassificationCode × cmd4

    Notes
    -----
    CmdCode is normalized as text, left-padded to 6 characters, and truncated
    to the first 4 characters.
    """
    data_dir = Path(data_dir)
    files_glob = str(data_dir / pattern)

    con = duckdb.connect(database=":memory:")

    try:
        con.execute(f"PRAGMA threads={int(threads)}")

        query = f"""
        WITH base AS (
            SELECT
                "{year_col}" AS year,
                "{hs_col}" AS hs,
                LPAD(CAST("{cmd_col}" AS VARCHAR), 6, '0') AS cmd6
            FROM read_csv_auto(
                ?,
                union_by_name = true,
                ignore_errors = true
            )
            WHERE "{year_col}" IS NOT NULL
              AND "{hs_col}" IS NOT NULL
              AND "{cmd_col}" IS NOT NULL
        ),

        grouped AS (
            SELECT
                year,
                hs,
                SUBSTR(cmd6, 1, 4) AS cmd4,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT cmd6) AS n_cmd6
            FROM base
            GROUP BY
                year,
                hs,
                cmd4
        ),

        with_totals AS (
            SELECT
                *,
                SUM(n_rows) OVER (
                    PARTITION BY year, hs
                ) AS total_rows_in_year_hs
            FROM grouped
        )

        SELECT
            year AS "{year_col}",
            hs AS "{hs_col}",
            cmd4,
            n_rows,
            n_cmd6,
            ROUND(
                CAST(n_rows AS DOUBLE)
                / NULLIF(CAST(total_rows_in_year_hs AS DOUBLE), 0),
                4
            ) AS share_rows_in_year_hs
        FROM with_totals
        ORDER BY
            "{year_col}",
            "{hs_col}",
            n_rows DESC
        """

        return con.execute(query, [files_glob]).fetchdf()

    finally:
        con.close()


def build_year_hs_cmd4_coverage_pandas(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    cmd_col: str = "CmdCode") -> pd.DataFrame:
    """
    Build coverage of HS4 commodity families by year and HS classification.

    Output level:
        year × HS classification × cmd4

    This helps identify which commodity families appear under each HS system
    in each year.
    """
    files = sorted(Path(data_dir).glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No files found in {data_dir} matching pattern {pattern!r}"
        )

    parts: list[pd.DataFrame] = []

    for path in files:
        df = pd.read_csv(
            path,
            usecols=[year_col, hs_col, cmd_col],
            dtype={
                year_col: "Int64",
                hs_col: "string",
                cmd_col: "string",
            },
        )

        if df.empty:
            continue

        df = add_cmd4(df, cmd_col=cmd_col)

        grouped = (
            df.groupby([year_col, hs_col, "cmd4"], dropna=False)
            .agg(
                n_rows=(cmd_col, "size"),
                n_cmd6=(cmd_col, "nunique"),
            )
            .reset_index()
        )

        parts.append(grouped)

    if not parts:
        return pd.DataFrame(
            columns=[
                year_col,
                hs_col,
                "cmd4",
                "n_rows",
                "n_cmd6",
                "share_rows_in_year_hs",
            ]
        )

    out = pd.concat(parts, ignore_index=True)

    out = (
        out.groupby([year_col, hs_col, "cmd4"], dropna=False)
        .agg(
            n_rows=("n_rows", "sum"),
            n_cmd6=("n_cmd6", "sum"),
        )
        .reset_index()
    )

    totals = out.groupby([year_col, hs_col], dropna=False)["n_rows"].transform("sum")

    out["share_rows_in_year_hs"] = (
        out["n_rows"] / totals.replace(0, pd.NA)
    ).round(4)

    return out.sort_values(
        [year_col, hs_col, "n_rows"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def build_year_hs_cmd4_coverage(
     data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    engine: str = "duckdb",
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    cmd_col: str = "CmdCode",
    threads: int = 16,
    show_progress: bool = False,
) -> pd.DataFrame:
    """
    Build year × HS classification × HS4 commodity-family coverage using selected backend.

    Supported engines:
    - duckdb
    - pandas
    """
    engine = engine.strip().lower()

    if engine == "duckdb":
        return build_year_hs_cmd4_coverage_duckdb(
            data_dir,
            pattern=pattern,
            year_col=year_col,
            hs_col=hs_col,
            cmd_col=cmd_col,
            threads=threads,
        )

    if engine == "pandas":
        return build_year_hs_cmd4_coverage_pandas(
            data_dir,
            pattern=pattern,
            year_col=year_col,
            hs_col=hs_col,
            cmd_col=cmd_col,
        )


    raise ValueError(
        f"Unknown engine: {engine!r}. "
        "Valid engines are: duckdb, pandas."
    )

def build_top_cmd4_by_year_hs(
    year_hs_cmd4: pd.DataFrame,
    *,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    n: int = 10,
) -> pd.DataFrame:
    """
    Return top N cmd4 families within each year × HS classification.
    """
    return (
        year_hs_cmd4.sort_values(
            [year_col, hs_col, "n_rows"],
            ascending=[True, True, False],
        )
        .groupby([year_col, hs_col], group_keys=False)
        .head(n)
        .reset_index(drop=True)
    )

def build_cmd4_hs_timeline(
    year_hs_cmd4: pd.DataFrame,
    *,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
) -> pd.DataFrame:
    """
    Build cmd4 × year timeline showing row counts by HS system.
    """
    pivot = year_hs_cmd4.pivot_table(
        index=["cmd4", year_col],
        columns=hs_col,
        values="n_rows",
        aggfunc="sum",
        fill_value=0,
    )

    return pivot.reset_index()

def build_cmd4_hs_diversity_summary(
    year_hs_cmd4: pd.DataFrame,
    *,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
) -> pd.DataFrame:
    """
    Summarize how many HS systems and years each cmd4 appears in.
    """
    summary = (
        year_hs_cmd4.groupby("cmd4", dropna=False)
        .agg(
            first_year=(year_col, "min"),
            last_year=(year_col, "max"),
            n_years=(year_col, "nunique"),
            n_hs_systems=(hs_col, "nunique"),
            total_rows=("n_rows", "sum"),
            total_cmd6=("n_cmd6", "sum"),
        )
        .reset_index()
    )

    return summary.sort_values(
        ["n_hs_systems", "total_rows"],
        ascending=[False, False],
    ).reset_index(drop=True)

def build_cmd4_hs_transition_events(
    year_hs_cmd4: pd.DataFrame,
    *,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
) -> pd.DataFrame:
    """
    Detect years where a cmd4 heading changes dominant HS system.
    """
    yearly = (
        year_hs_cmd4.sort_values("n_rows", ascending=False)
        .groupby(["cmd4", year_col], as_index=False)
        .first()
    )

    yearly = yearly.sort_values(["cmd4", year_col])

    yearly["previous_hs"] = yearly.groupby("cmd4")[hs_col].shift(1)
    yearly["previous_year"] = yearly.groupby("cmd4")[year_col].shift(1)

    transitions = yearly[
        yearly["previous_hs"].notna()
        & (yearly[hs_col] != yearly["previous_hs"])
    ].copy()

    return transitions[
        [
            "cmd4",
            "previous_year",
            year_col,
            "previous_hs",
            hs_col,
            "n_rows",
            "n_cmd6",
            "share_rows_in_year_hs",
        ]
    ].reset_index(drop=True)

def build_reporter_year_hs_coverage(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    input_format: str = "csv",
    engine: str = "duckdb",
    threads: int = 16,
    columns: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Build reporter × year × HS classification coverage.
    """
    engine = engine.strip().lower()

    if engine == "duckdb":
        return build_reporter_year_hs_coverage_duckdb(
            data_dir,
            pattern=pattern,
            input_format=input_format,
            threads=threads,
            columns=columns,
        )

    raise ValueError(
        f"Unknown engine for reporter-year coverage: {engine!r}. "
        "Currently supported: duckdb."
    )

    
def build_hs_system_overall_summary(
    year_hs_counts: pd.DataFrame,
    *,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    value_col: str = "n_rows",
) -> pd.DataFrame:
    """
    Build overall HS-system coverage summary across all years.

    Output columns:
        ClassificationCode
        n_rows
        share_pct
        first_year
        last_year
        n_years
    """
    total_rows = year_hs_counts[value_col].sum()

    summary = (
        year_hs_counts.groupby(hs_col, dropna=False)
        .agg(
            n_rows=(value_col, "sum"),
            first_year=(year_col, "min"),
            last_year=(year_col, "max"),
            n_years=(year_col, "nunique"),
        )
        .reset_index()
    )

    summary["share_pct"] = (summary["n_rows"] / total_rows * 100).round(2)

    summary = summary.sort_values("n_rows", ascending=False).reset_index(drop=True)

    return summary
    
def build_year_hs_counts(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    input_format: str = "csv",
    engine: str = "duckdb",
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    threads: int = 16,
    show_progress: bool = False,
) -> pd.DataFrame:
    """
    Build year × HS-system row counts using selected backend.

    Supported engines:
    - duckdb
    - polars
    - pandas
    """
    engine = engine.strip().lower()
    input_format = input_format.strip().lower()

    if engine == "duckdb":
        return build_year_hs_counts_duckdb(
            data_dir,
            pattern=pattern,
            input_format=input_format,
            year_col=year_col,
            hs_col=hs_col,
            threads=threads,
        )

    if engine == "polars":
        return build_year_hs_counts_polars(
            data_dir,
            pattern=pattern,
            year_col=year_col,
            hs_col=hs_col,
        )

    if engine == "pandas":
        return build_year_hs_counts_pandas(
            data_dir,
            pattern=pattern,
            year_col=year_col,
            hs_col=hs_col,
            progress_every=1000,
            show_progress=show_progress,
        )

    raise ValueError(
        f"Unknown engine: {engine!r}. "
        "Valid engines are: duckdb, polars, pandas."
    )

def make_year_hs_count_pivot(
    year_hs_counts: pd.DataFrame,
    *,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    value_col: str = "n_rows",
) -> pd.DataFrame:
    """
    Convert long-format year × HS counts into a wide count pivot.
    """
    pivot = year_hs_counts.pivot_table(
        index=year_col,
        columns=hs_col,
        values=value_col,
        aggfunc="sum",
        fill_value=0,
    )

    pivot = pivot.sort_index()
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    return pivot


def make_year_hs_percentage_pivot(
    count_pivot: pd.DataFrame,
    *,
    decimals: int = 2,
    suffix: str = "_pct",
) -> pd.DataFrame:
    """
    Convert a year × HS count pivot into row-wise percentages.
    """
    totals = count_pivot.sum(axis=1)
    pct = count_pivot.div(totals.replace(0, pd.NA), axis=0) * 100

    pct.columns = [f"{col}{suffix}" for col in pct.columns]

    return pct.round(decimals)


def build_year_hs_mix_summary(
    count_pivot: pd.DataFrame,
    *,
    clean_threshold: float = 95.0,
    mostly_clean_threshold: float = 90.0,
) -> pd.DataFrame:
    """
    Build a compact summary of HS-system dominance by year.
    """
    summary = pd.DataFrame(index=count_pivot.index)

    summary["total_rows"] = count_pivot.sum(axis=1)
    summary["dominant_hs"] = count_pivot.idxmax(axis=1)
    summary["dominant_rows"] = count_pivot.max(axis=1)
    summary["n_active_hs"] = (count_pivot > 0).sum(axis=1)

    summary["dominant_share_pct"] = (
        summary["dominant_rows"] / summary["total_rows"] * 100
    ).round(2)

    def classify(share: float) -> str:
        if share >= clean_threshold:
            return "clean"
        if share >= mostly_clean_threshold:
            return "mostly_clean"
        return "mixed_transition"

    summary["mix_status"] = summary["dominant_share_pct"].apply(classify)

    return summary.reset_index()

def build_hs_coverage_summary_tables(
    df: pd.DataFrame,
    *,
    dominance_metric: str = "share_rows_in_reporter_year",
) -> dict[str, pd.DataFrame]:
    """
    Build all main HS-coverage summary tables.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary with:

        - reporter_hs_timeline
        - reporter_year_dominant_hs
        - hs_transition_events
        - mixed_classification_reporter_years
    """

    enriched = add_reporter_year_shares(df)

    return {
        "reporter_hs_timeline": build_reporter_hs_timeline(
            enriched,
            dominance_metric=dominance_metric,
        ),
        "reporter_year_dominant_hs": build_reporter_year_dominant_hs(
            enriched,
            dominance_metric=dominance_metric,
        ),
        "hs_transition_events": build_hs_transition_events(
            enriched,
            dominance_metric=dominance_metric,
        ),
        "mixed_classification_reporter_years": build_mixed_classification_reporter_years(
            enriched,
            dominance_metric=dominance_metric,
        ),
    }





def build_year_hs_counts_duckdb(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    input_format: str,
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    threads: int = 16,
) -> pd.DataFrame:
    """
    Build year × HS-system counts using DuckDB.
    """
    data_dir = Path(data_dir)
    #input_format = cfg.coverage.input.format

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    glob_path = str(data_dir / pattern)
    year_id = _quote_ident(year_col)
    hs_id = _quote_ident(hs_col)

    scan = duckdb_scan_relation(
        path=glob_path,
        file_format=input_format,
        alias = "src")

    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={int(threads)}")

    query = f"""
        SELECT
            CAST({year_id} AS INTEGER) AS {year_id},
            CAST({hs_id} AS VARCHAR) AS {hs_id},
            COUNT(*) AS n_rows
        FROM {scan}
        GROUP BY 1, 2
        ORDER BY 1, 2
    """

    try:
        return con.execute(query).df()
    finally:
        con.close()


def build_year_hs_counts_polars(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
) -> pd.DataFrame:
    """
    Build year × HS-system counts using Polars lazy scanning.
    """
    data_dir = Path(data_dir)
    glob_path = str(data_dir / pattern)

    result = (
        pl.scan_csv(
            glob_path,
            infer_schema_length=1000,
        )
        .select([
            pl.col(year_col).cast(pl.Int32, strict=False),
            pl.col(hs_col).cast(pl.Utf8, strict=False),
        ])
        .group_by([year_col, hs_col])
        .len()
        .rename({"len": "n_rows"})
        .sort([year_col, hs_col])
        .collect()
    )

    return result.to_pandas()





def build_year_hs_counts_pandas(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    year_col: str = "RefYear",
    hs_col: str = "ClassificationCode",
    progress_every: int = 1000,
    show_progress: bool = False,
) -> pd.DataFrame:
    """
    Build year × HS-system counts using pandas.

    This is the transparent/debug backend.
    """
    files = _find_csv_files(data_dir, pattern=pattern)

    parts: list[pd.DataFrame] = []
    errors: list[tuple[str, str, str]] = []

    for path in progress_bar(files, enabled=show_progress):
        try:
            df = pd.read_csv(
                path,
                usecols=[year_col, hs_col],
                dtype={
                    year_col: "Int64",
                    hs_col: "string",
                },
            )

            if df.empty:
                continue

            grouped = (
                df.groupby([year_col, hs_col], dropna=False)
                .size()
                .reset_index(name="n_rows")
            )

            parts.append(grouped)

        except Exception as exc:
            errors.append((str(path), type(exc).__name__, str(exc)[:300])) 

    if not parts:
        raise ValueError("No non-empty data found while building year-HS counts.")

    year_hs = pd.concat(parts, ignore_index=True)

    result = (
        year_hs.groupby([year_col, hs_col], dropna=False)["n_rows"]
        .sum()
        .reset_index()
        .sort_values([year_col, hs_col])
        .reset_index(drop=True)
    )

    if errors:
        print(f"WARNING: {len(errors)} file(s) failed while building counts.")
        for error in errors[:10]:
            print(error)

    return result


def build_reporter_year_hs_coverage_duckdb(
    data_dir: str | Path,
    *,
    pattern: str = "*.csv",
    input_format: str,
    threads: int = 16,
    columns: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Build reporter × year × HS classification coverage using DuckDB.

    The `columns` dict maps logical names to source column names.

    Expected logical keys:
        reporter_code
        reporter_iso
        reporter_desc
        year
        hs
        hs_search
        original
        cmd
        flow
        value
        netweight
    """
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory does not exist: {data_dir}"
        )

    columns = columns or {}

    reporter_code_col = columns.get(
        "reporter_code",
        "ReporterCode",
    )
    reporter_iso_col = columns.get(
        "reporter_iso",
        "ReporterISO",
    )
    reporter_desc_col = columns.get(
        "reporter_desc",
        "ReporterDesc",
    )
    year_col = columns.get(
        "year",
        "RefYear",
    )
    hs_col = columns.get(
        "hs",
        "ClassificationCode",
    )
    hs_search_col = columns.get(
        "hs_search",
        "ClassificationSearchCode",
    )
    original_col = columns.get(
        "original",
        "IsOriginalClassification",
    )
    cmd_col = columns.get(
        "cmd",
        "CmdCode",
    )
    flow_col = columns.get(
        "flow",
        "FlowCode",
    )
    value_col = columns.get(
        "value",
        "PrimaryValue",
    )
    netweight_col = columns.get(
        "netweight",
        "NetWgt",
    )

    glob_path = str(
        data_dir / pattern
    )

    scan = duckdb_scan_relation(
        path=glob_path,
        file_format=input_format,
        alias="src",
    )

    con = duckdb.connect(
        database=":memory:"
    )

    con.execute(
        f"PRAGMA threads={int(threads)}"
    )

    query = f"""
        WITH base AS (
            SELECT
                CAST(
                    {_quote_ident(reporter_code_col)}
                    AS INTEGER
                ) AS ReporterCode,

                CAST(
                    {_quote_ident(reporter_iso_col)}
                    AS VARCHAR
                ) AS ReporterISO,

                CAST(
                    {_quote_ident(reporter_desc_col)}
                    AS VARCHAR
                ) AS ReporterDesc,

                CAST(
                    {_quote_ident(year_col)}
                    AS INTEGER
                ) AS RefYear,

                CAST(
                    {_quote_ident(hs_col)}
                    AS VARCHAR
                ) AS ClassificationCode,

                CAST(
                    {_quote_ident(hs_search_col)}
                    AS VARCHAR
                ) AS ClassificationSearchCode,

                CAST(
                    {_quote_ident(original_col)}
                    AS BOOLEAN
                ) AS IsOriginalClassification,

                CAST(
                    {_quote_ident(cmd_col)}
                    AS VARCHAR
                ) AS CmdCode,

                CAST(
                    {_quote_ident(flow_col)}
                    AS VARCHAR
                ) AS FlowCode,

                CAST(
                    {_quote_ident(value_col)}
                    AS DOUBLE
                ) AS PrimaryValue,

                CAST(
                    {_quote_ident(netweight_col)}
                    AS DOUBLE
                ) AS NetWgt

            FROM {scan}
        ),

        grouped AS (
            SELECT
                ReporterCode,
                ReporterISO,
                ReporterDesc,
                RefYear,
                ClassificationCode,
                ClassificationSearchCode,
                IsOriginalClassification,

                COUNT(*) AS n_rows,
                COUNT(DISTINCT CmdCode)
                    AS n_cmd_codes,
                COUNT(DISTINCT FlowCode)
                    AS n_flows,

                SUM(PrimaryValue)
                    AS primary_value_total,

                SUM(NetWgt)
                    AS netwgt_total

            FROM base

            GROUP BY
                ReporterCode,
                ReporterISO,
                ReporterDesc,
                RefYear,
                ClassificationCode,
                ClassificationSearchCode,
                IsOriginalClassification
        )

        SELECT
            *,
            n_rows * 1.0
            / SUM(n_rows) OVER (
                PARTITION BY
                    ReporterCode,
                    RefYear
            ) AS share_rows_in_reporter_year

        FROM grouped

        ORDER BY
            ReporterCode,
            RefYear,
            ClassificationCode
    """

    try:
        return con.execute(query).df()
    finally:
        con.close()