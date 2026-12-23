"""Unit tests for the join-rate helpers behind the simulator key audit."""

import polars as pl

from src.data import audit_sim_keys as audit


def test_match_rate_counts_missing_keys_as_unmatched():
    left = pl.DataFrame({"season": [2020, 2020, 2020, 2021],
                         "gsis_id": ["a", "b", None, "a"]})
    right = pl.DataFrame({"season": [2020, 2020], "gsis_id": ["a", None]})

    assert audit.match_rate(left, right, ["season", "gsis_id"]) == (1, 4)


def test_match_rate_does_not_inflate_on_duplicate_right_keys():
    left = pl.DataFrame({"gsis_id": ["a", "b"]})
    right = pl.DataFrame({"gsis_id": ["a", "a", "a"]})

    assert audit.match_rate(left, right, ["gsis_id"]) == (1, 2)


def test_missing_pct_treats_blank_and_zero_placeholders_as_missing():
    frame = pl.DataFrame({"position": ["QB", "", None, "WR"],
                          "year_signed": [2020, 0, 2021, None]})

    assert audit.missing_pct(frame, "position") == 50.0
    assert audit.missing_pct(frame, "year_signed", zero_is_missing=True) == 50.0


def test_contract_seasons_expands_each_deal_over_the_years_it_covers():
    contracts = pl.DataFrame({"gsis_id": ["a", "b", None],
                              "year_signed": [2020, 0, 2020],
                              "years": [3, 2, 1]})

    out = audit.contract_seasons(contracts).sort("season")

    assert out["season"].to_list() == [2020, 2021, 2022]
    assert out["years_remaining"].to_list() == [3, 2, 1]
    assert out["gsis_id"].unique().to_list() == ["a"]
