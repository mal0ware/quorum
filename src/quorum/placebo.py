"""Placebo test, added 2026-12-16: random size-matched firms with no insider cluster.

For every priced cluster event, one placebo firm is drawn at random from the
:data:`POOL` stocks nearest to the event stock in log dollar volume (the only size
measure in the data) that are liquid in the entry month, have a return on the
entry day, are not the event stock, and had no cluster of their own within
``events.CONTROL_EXCLUSION_DAYS`` days of the event. The placebo firm gets the
event's date and is measured exactly like a real event, against its own five
matched controls. So any abnormal return a placebo set shows comes from the
method (size matching, the survivorship of the price file, the event dates),
not from insiders.

Repeating the draw gives a distribution of the placebo mean beside the real
cluster mean. Uses only the files already in ``data/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from quorum import events
from quorum.prices import Panel

POOL = 20


def cluster_days_by_column(
    panel: Panel, clusters: pd.DataFrame
) -> dict[int, NDArray[np.datetime64]]:
    """Sorted cluster days of each panel column that had any cluster."""
    lookup = {s: i for i, s in enumerate(panel.symbols)}
    known = clusters[clusters["symbol"].isin(lookup)]
    return {
        lookup[str(symbol)]: np.sort(days.to_numpy(dtype="datetime64[D]"))
        for symbol, days in known.groupby("symbol", sort=False)["event_date"]
    }


def draw_placebos(
    panel: Panel,
    real: pd.DataFrame,
    cluster_days: dict[int, NDArray[np.datetime64]],
    rng: np.random.Generator,
    pool: int = POOL,
) -> pd.DataFrame:
    """One placebo firm per real event: ``symbol`` and ``event_date``.

    ``real`` holds priced events (``symbol``, ``event_date``). Events with no
    eligible firm are dropped.
    """
    lookup = {s: i for i, s in enumerate(panel.symbols)}
    col = np.array([lookup[s] for s in real["symbol"]], dtype=np.int64)
    entry = events.entry_index(panel.dates, real["event_date"])
    day = real["event_date"].to_numpy(dtype="datetime64[D]")
    span = np.timedelta64(events.CONTROL_EXCLUSION_DAYS, "D")
    with np.errstate(invalid="ignore", divide="ignore"):
        log_dv = np.log(panel.dollar_volume)
    symbols, dates = [], []
    for i in range(len(real)):
        month = panel.month_of_day[entry[i]]
        target = log_dv[month, col[i]]
        ok = panel.liquid[month] & np.isfinite(panel.ret[entry[i]]) & np.isfinite(log_dv[month])
        ok[col[i]] = False
        candidates = np.flatnonzero(ok)
        if not np.isfinite(target) or len(candidates) == 0:
            continue
        order = candidates[np.argsort(np.abs(log_dv[month, candidates] - target), kind="stable")]
        picked: list[int] = []
        for c in order:
            days = cluster_days.get(int(c))
            if days is not None:
                k = int(np.searchsorted(days, day[i] - span, side="left"))
                if k < len(days) and days[k] <= day[i] + span:
                    continue
            picked.append(int(c))
            if len(picked) == pool:
                break
        if not picked:
            continue
        symbols.append(panel.symbols[picked[int(rng.integers(len(picked)))]])
        dates.append(real["event_date"].iloc[i])
    return pd.DataFrame({"symbol": symbols, "event_date": pd.to_datetime(dates)})


@dataclass(frozen=True)
class PlaceboRun:
    """Mean abnormal return against matched controls at one horizon, by period."""

    means: pd.DataFrame  # one row per draw: draw, pre, post, events_pre, events_post
    real_pre: float
    real_post: float


def period_means(
    er: events.EventReturns, horizon: int, split: pd.Timestamp
) -> tuple[float, float, int, int]:
    x = er.bhar(events.CONTROLS)[:, horizon]
    pre = (er.events["event_date"] < split).to_numpy()
    ok = np.isfinite(x)
    a, b = x[ok & pre], x[ok & ~pre]
    return float(a.mean()), float(b.mean()), len(a), len(b)


def run(
    real: events.EventReturns,
    clusters: pd.DataFrame,
    panel: Panel,
    wealth: NDArray[np.float64],
    universe: NDArray[np.float64],
    horizon: int,
    split: pd.Timestamp,
    draws: int,
    seed: int,
) -> PlaceboRun:
    """``draws`` placebo sets, each measured like the real events."""
    rng = np.random.default_rng(seed)
    days = cluster_days_by_column(panel, clusters)
    rows = []
    for d in range(draws):
        fake = draw_placebos(panel, real.events, days, rng)
        er = events.measure(fake, panel, wealth, universe, {}, clusters=clusters)
        pre, post, n_pre, n_post = period_means(er, horizon, split)
        rows.append(
            {"draw": d, "pre": pre, "post": post, "events_pre": n_pre, "events_post": n_post}
        )
    real_pre, real_post, _, _ = period_means(real, horizon, split)
    return PlaceboRun(pd.DataFrame(rows), real_pre, real_post)


def summary(result: PlaceboRun) -> pd.DataFrame:
    """Placebo distribution beside the real mean, by period.

    ``p_one_sided`` is (1 + draws with a placebo mean at or above the real one) /
    (1 + draws).
    """
    out = []
    for period, real in (("pre", result.real_pre), ("post", result.real_post)):
        x = result.means[period].to_numpy(dtype=np.float64)
        out.append(
            {
                "period": period,
                "real_mean": real,
                "placebo_mean": float(x.mean()),
                "placebo_sd": float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
                "placebo_p2_5": float(np.quantile(x, 0.025)),
                "placebo_p97_5": float(np.quantile(x, 0.975)),
                "p_one_sided": (1 + int((x >= real).sum())) / (1 + len(x)),
                "draws": len(x),
            }
        )
    return pd.DataFrame(out)
