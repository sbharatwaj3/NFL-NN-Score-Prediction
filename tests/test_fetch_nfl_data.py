"""Unit tests for the ingestion script's file handling (no network access)."""

import polars as pl

from src.data import fetch_nfl_data as fetch


def make_loader(calls, value):
    def loader():
        calls.append(value)
        return pl.DataFrame({"x": [value]})

    return loader


def test_skip_existing_keeps_file_and_does_not_call_loader(tmp_path):
    calls = []
    pl.DataFrame({"x": [1]}).write_parquet(tmp_path / "trades.parquet")

    fetch.fetch_all(tmp_path, skip_existing=True, loaders={"trades": make_loader(calls, 2)})

    assert calls == []
    assert pl.read_parquet(tmp_path / "trades.parquet")["x"].to_list() == [1]


def test_without_skip_existing_the_file_is_redownloaded(tmp_path):
    calls = []
    pl.DataFrame({"x": [1]}).write_parquet(tmp_path / "trades.parquet")

    fetch.fetch_all(tmp_path, skip_existing=False, loaders={"trades": make_loader(calls, 2)})

    assert calls == [2]
    assert pl.read_parquet(tmp_path / "trades.parquet")["x"].to_list() == [2]


def test_every_requested_dataset_has_a_loader():
    assert set(fetch.LOADERS) == {
        "schedules", "pbp", "rosters_weekly", "injuries",
        "snap_counts", "draft_picks", "contracts", "trades",
        # 2014 warm-up: only used to seed 2015 Week 1 priors without leakage.
        "schedules_warmup", "pbp_warmup",
    }
