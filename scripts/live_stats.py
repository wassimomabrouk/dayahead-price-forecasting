"""
The live record measured against naive baselines and a battery.

Everything comes from the committed forecast log, so anyone with the
repository can reproduce the figures in DESIGN.md section 29 without
downloading price data. Run from the repository root:

    python scripts/live_stats.py --until 2026-12-31

The baselines need the price one day or seven days earlier. A day whose
earlier price is not in the log is left out for the model and the baseline
alike. Those are the days that follow a gap in the record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dayahead import config as cfg  # noqa: E402
from dayahead.forecast.daily import LOG_PATH  # noqa: E402
from dayahead.value.battery import run_strategy  # noqa: E402

BLOCK_DAYS = 5
DRAWS = 5000


def load(until: str) -> pd.DataFrame:
    d = pd.read_csv(LOG_PATH)
    t = pd.to_datetime(d["delivery_hour_local"], utc=True).dt.tz_convert(cfg.LOCAL_TZ)
    d["t"], d["hour"] = t, t.dt.hour
    d["day"] = t.dt.tz_localize(None).dt.normalize()
    d = d[(d["day"] <= pd.Timestamp(until)) & d["y_true"].notna()
          & d["y_pred"].notna()].copy()
    y = d.set_index(["day", "hour"])["y_true"]
    y = y[~y.index.duplicated()]
    for name, lag in (("b2", 1), ("b1", 7)):
        key = pd.MultiIndex.from_arrays(
            [d["day"] - pd.Timedelta(days=lag), d["hour"]])
        d[name] = y.reindex(key).to_numpy()
    d["err"] = (d["y_true"] - d["y_pred"]).abs()
    d["covered"] = d["y_true"].between(d["q10"], d["q90"])
    d["width"] = d["q90"] - d["q10"]
    return d


def interval(daily: pd.Series) -> list[float]:
    """95% interval for a daily mean, resampling blocks of five days."""
    a, n = daily.to_numpy(dtype=float), len(daily)
    rng = np.random.default_rng(0)
    means = [np.concatenate([a[(s + np.arange(BLOCK_DAYS)) % n]
                             for s in rng.integers(0, n, n // BLOCK_DAYS + 1)]
                            )[:n].mean() for _ in range(DRAWS)]
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def describe(g: pd.DataFrame) -> dict:
    out = {"days": int(g["day"].nunique()), "mae": g["err"].mean(),
           "coverage": g["covered"].mean(), "width": g["width"].mean()}
    for name in ("b2", "b1"):
        m = g[g[name].notna()]
        naive = (m["y_true"] - m[name]).abs().mean()
        out.update({f"{name}_days": int(m["day"].nunique()),
                    f"{name}_model_mae": m["err"].mean(), f"{name}_mae": naive,
                    f"{name}_skill": 1 - m["err"].mean() / naive})
    return out


def battery(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The section 25 battery, dispatched on the model and on yesterday."""
    g = d[d["b2"].notna()].set_index("t")
    runs = {n: run_strategy(g, c).set_index("date")["revenue"] for n, c in
            (("perfect", "y_true"), ("model", "y_pred"), ("naive", "b2"))}
    r = pd.DataFrame(runs)
    gain = r["model"] - r["naive"]
    total = r.sum()
    return r, {"days": len(r), **{k: float(v) for k, v in total.items()},
               "model_share": float(total["model"] / total["perfect"]),
               "naive_share": float(total["naive"] / total["perfect"]),
               "gain_per_day": float(gain.mean()),
               "gain_per_day_95": interval(gain)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2026-12-31", help="last delivery day")
    d = load(ap.parse_args().until)

    month = d["day"].dt.strftime("%Y-%m")
    midday = d["hour"].between(10, 16)
    rows = {"all": d, **{m: g for m, g in d.groupby(month)},
            "hours 10-16": d[midday], "other hours": d[~midday],
            "price <= 5": d[d["y_true"] <= 5],
            "without 3 Dec": d[d["day"] != "2026-12-03"]}
    table = pd.DataFrame({k: describe(g) for k, g in rows.items()}).T

    calendar = pd.date_range(d["day"].min(), d["day"].max())
    m = d[d["b2"].notna()]
    gain = ((m["y_true"] - m["b2"]).abs() - m["err"]).groupby(m["day"]).mean()
    r, b = battery(d)
    by_month = r.groupby(r.index.strftime("%Y-%m")).sum()
    summary = {
        "first_day": f"{d['day'].min():%Y-%m-%d}",
        "last_day": f"{d['day'].max():%Y-%m-%d}",
        "calendar_days": len(calendar), "forecast_days": int(d["day"].nunique()),
        "missing_days": [f"{x:%Y-%m-%d}" for x in calendar.difference(d["day"])],
        **{k: float(v) for k, v in describe(d).items()},
        "days_better_than_b2": float((gain > 0).mean()),
        "mae_gain_vs_b2_95": interval(gain),
        "coverage_95": interval(d.groupby("day")["covered"].mean()),
        "battery": b,
    }

    print(table.astype(float).round(3).to_string())
    print("\nbattery, EUR per MW")
    print(by_month.assign(model_share=by_month["model"] / by_month["perfect"],
                          naive_share=by_month["naive"] / by_month["perfect"]
                          ).round(3).to_string())
    print("\n" + json.dumps(summary, indent=2))
    table.astype(float).round(4).to_csv(cfg.REPORTS / "live_by_group.csv",
                                        index_label="group")
    (cfg.REPORTS / "live_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
