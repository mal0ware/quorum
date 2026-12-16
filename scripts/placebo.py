"""Placebo test: random size-matched firms with no insider cluster.

    uv run python scripts/placebo.py [--draws 149] [--fast]

Reads only the files already in data/ (checked against results/data_manifest.csv
first, like reproduce.py) and makes no network calls. Writes
results/placebo.csv and results/placebo_draws.csv. ``--fast`` runs on the seeded
synthetic data set and writes to results_fast/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quorum import dataset, events, pipeline, placebo, routine, synthetic
from reproduce import MANIFEST, manifest, verify_snapshot

ROOT = Path(__file__).resolve().parents[1]


def real_events(
    inputs: dataset.Inputs, config: pipeline.Config
) -> tuple[events.EventReturns, pd.DataFrame, np.ndarray, np.ndarray]:
    """The priced cluster events, as in :func:`quorum.pipeline.run`."""
    trades = inputs.trades
    labels = routine.classify_insiders(trades)
    trades = trades.assign(
        label=routine.label_trades(trades, labels),
        symbol=trades["issuer_cik"].map(inputs.cik_map),
    )
    buys = trades[trades["side"] == "P"]
    wealth = events.wealth_index(inputs.panel.ret)
    universe = events.universe_table(wealth, inputs.panel, max(config.horizons))
    found = pipeline.find_events(
        buys, labels, inputs.cik_map, config, config.min_insiders, config.window_days
    )
    usable = found[(found["median_price"] >= config.min_price) & found["symbol"].notna()]
    er = events.measure(usable, inputs.panel, wealth, universe, {}, clusters=found)
    return er, found, wealth, universe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true", help="synthetic data, no data/ needed")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--draws", type=int, default=149)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    started = time.time()
    config = pipeline.Config()
    if args.fast:
        inputs, out = synthetic.make(seed=0), ROOT / "results_fast"
        print("synthetic data: these numbers are not findings")
    else:
        verify_snapshot(manifest(args.data_dir), MANIFEST, accept=False)
        inputs, out = dataset.load_inputs(args.data_dir), ROOT / "results"
    er, found, wealth, universe = real_events(inputs, config)
    result = placebo.run(
        er,
        found,
        inputs.panel,
        wealth,
        universe,
        config.headline_horizon,
        pd.Timestamp(config.split_date),
        args.draws,
        args.seed,
    )
    table = placebo.summary(result)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "placebo.csv", index=False, float_format="%.6g", lineterminator="\n")
    result.means.to_csv(
        out / "placebo_draws.csv", index=False, float_format="%.6g", lineterminator="\n"
    )
    print(table.to_string(index=False))
    print(f"wrote {out} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
