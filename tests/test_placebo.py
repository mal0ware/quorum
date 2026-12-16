"""Placebo test on random size-matched firms with no cluster, on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from placebo import real_events
from quorum import events, pipeline, placebo, synthetic
from quorum.dataset import Inputs


def test_placebo_firms_are_eligible_and_never_have_a_cluster_nearby(
    synthetic_inputs: Inputs,
) -> None:
    config = pipeline.Config()
    er, found, _, _ = real_events(synthetic_inputs, config)
    panel = synthetic_inputs.panel
    days = placebo.cluster_days_by_column(panel, found)
    fake = placebo.draw_placebos(panel, er.events, days, np.random.default_rng(0))
    assert 0 < len(fake) <= len(er.events)
    lookup = {s: i for i, s in enumerate(panel.symbols)}
    entry = events.entry_index(panel.dates, fake["event_date"])
    span = pd.Timedelta(days=events.CONTROL_EXCLUSION_DAYS)
    for symbol, when, e in zip(fake["symbol"], fake["event_date"], entry, strict=True):
        c = lookup[symbol]
        assert panel.liquid[panel.month_of_day[e], c]
        assert np.isfinite(panel.ret[e, c])
        own = found.loc[found["symbol"] == symbol, "event_date"]
        assert not ((own >= when - span) & (own <= when + span)).any()
    # Every placebo date is a real event date, so the timing of events is kept.
    assert set(fake["event_date"]) <= set(er.events["event_date"])


def test_planted_drift_stands_out_from_the_placebo(synthetic_inputs: Inputs) -> None:
    # The synthetic set plants a drift after clusters before the split and none after.
    config = pipeline.Config()
    er, found, wealth, universe = real_events(synthetic_inputs, config)
    split = pd.Timestamp(synthetic.SPLIT_DATE)
    result = placebo.run(er, found, synthetic_inputs.panel, wealth, universe, 63, split, 10, 1)
    table = placebo.summary(result).set_index("period")
    assert abs(table.loc["pre", "placebo_mean"]) < 0.02
    assert table.loc["pre", "real_mean"] > table.loc["pre", "placebo_p97_5"]
    assert table.loc["pre", "p_one_sided"] == 1 / 11
