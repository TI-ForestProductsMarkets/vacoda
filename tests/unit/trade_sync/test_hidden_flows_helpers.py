from __future__ import annotations

import pandas as pd

from vacoda.steps.trade_sync.hidden_flows import (
    HiddenFlowMatchConfig,
    add_price_if_missing,
    closeness_from_rel_gap,
    estimation_quality_score,
    find_best_hidden_matches,
    infer_opposite_flow_map,
    safe_rel_gap,
    year_score,
)


def test_safe_rel_gap_returns_expected_values() -> None:
    result = safe_rel_gap(pd.Series([10.0, 20.0]), pd.Series([10.0, 10.0]))
    assert result.tolist() == [0.0, 0.5]


def test_closeness_from_rel_gap_clamps_between_zero_and_one() -> None:
    rel_gap = pd.Series([0.0, 0.1, 0.3, 0.8])
    score = closeness_from_rel_gap(rel_gap, tol=0.3)

    assert score.iloc[0] == 1.0
    assert score.iloc[1] > 0.0
    assert score.iloc[2] == 0.0
    assert score.iloc[3] == 0.0


def test_year_score_handles_zero_and_nonzero_window() -> None:
    years = pd.Series([2023, 2024, 2025])

    score_zero = year_score(2024, years, year_window=0)
    assert score_zero.tolist() == [0.0, 1.0, 0.0]

    score_window = year_score(2024, years, year_window=1)
    assert score_window.tolist() == [0.0, 1.0, 0.0]


def test_estimation_quality_score_prefers_non_estimated() -> None:
    score = estimation_quality_score(pd.Series([0, 2, 4, 6, 9]))
    assert score.tolist() == [1.0, 0.7, 0.5, 0.2, 0.5]


def test_add_price_if_missing_computes_from_value_and_weight() -> None:
    df = pd.DataFrame(
        [
            {"value_raw": 100.0, "netweight_kg": 20.0},
            {"value_raw": 30.0, "netweight_kg": 0.0},
        ]
    )

    out = add_price_if_missing(df)
    assert out["calc_price_per_kg"].iloc[0] == 5.0
    assert pd.isna(out["calc_price_per_kg"].iloc[1])


def test_infer_opposite_flow_map_detects_common_mapping() -> None:
    df = pd.DataFrame({"flow_code": [1, 2, 1, 2]})
    mapping = infer_opposite_flow_map(df)
    assert mapping == {1: [2], 2: [1]}


def test_find_best_hidden_matches_returns_sorted_candidates() -> None:
    df = pd.DataFrame(
        [
            {
                "reporter_code": "DEU",
                "partner_code": "NLD",
                "commodity_code": "4401",
                "year": 2024,
                "flow_code": 1,
                "value_raw": 100.0,
                "netweight_kg": 20.0,
                "estimation_code": 0,
            },
            {
                "reporter_code": "USA",
                "partner_code": "NLD",
                "commodity_code": "4401",
                "year": 2024,
                "flow_code": 2,
                "value_raw": 95.0,
                "netweight_kg": 19.0,
                "estimation_code": 0,
            },
            {
                "reporter_code": "BRA",
                "partner_code": "DEU",
                "commodity_code": "4401",
                "year": 2024,
                "flow_code": 2,
                "value_raw": 70.0,
                "netweight_kg": 10.0,
                "estimation_code": 6,
            },
        ]
    )

    target = df.iloc[0]

    result = find_best_hidden_matches(
        target_row=target,
        df=df,
        config=HiddenFlowMatchConfig(year_window=1, max_candidates=10),
        top_k=2,
    )

    assert not result.empty
    assert "match_score" in result.columns
    non_null_scores = result["match_score"].dropna().tolist()
    assert non_null_scores
    assert non_null_scores == sorted(non_null_scores, reverse=True)
