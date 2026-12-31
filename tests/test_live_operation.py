"""
Regression tests for what broke in live operation, September to December
2026. DESIGN.md section 29 describes each failure.
"""

import numpy as np
import pandas as pd
import pytest

from dayahead import config as cfg
from dayahead.data import validate
from dayahead.features import build
from dayahead.forecast import daily, page
from dayahead.models import nhits

TZ = cfg.LOCAL_TZ


# ---------------------------------------------------- holes in the history
def _history(*holes):
    ds = pd.date_range("2026-09-01", "2026-11-22 23:00", freq="h")
    df = pd.DataFrame({"unique_id": "DE_LU", "ds": ds, "y": 1.0})
    for start, end in holes:
        df = df[(df["ds"] < start) | (df["ds"] >= end)]
    return df.reset_index(drop=True)


def test_separate_short_holes_do_not_add_up_to_a_refusal():
    m = nhits.NHiTSForecaster()
    out = m._contiguous(_history(("2026-09-13", "2026-09-14"),
                                 ("2026-11-20", "2026-11-22")))
    assert m._bridged_hours == 72
    assert out["y"].notna().all()


def test_one_long_hole_is_still_refused():
    with pytest.raises(RuntimeError, match="72 consecutive hours"):
        nhits.NHiTSForecaster()._contiguous(
            _history(("2026-11-10", "2026-11-13")))


# ------------------------------------------------------------ the daily run
class _Model:
    value = 50.0

    def __init__(self, *args, **kwargs):
        pass

    def fit(self, X, y):
        return self

    def predict_quantiles(self, X):
        return {q: np.full(len(X), self.value) for q in daily.QUANTILES}

    def report(self):
        return {"last_error": "the stated reason"}


def _run(monkeypatch, tmp_path, unpublished=(), value=50.0):
    """Run the job as of 10:30 on 22 November, target day the 23rd."""
    idx = pd.date_range("2026-11-01", "2026-11-23 23:00", freq="h", tz=TZ)
    panel = pd.DataFrame({cfg.TARGET: 50.0, "fc_load": 4e4}, index=idx)
    for day in ("2026-11-23", *unpublished):
        panel.loc[panel.index.normalize() == pd.Timestamp(day, tz=TZ),
                  cfg.TARGET] = np.nan

    def features(panel):
        X = panel.tz_convert(TZ)
        return pd.DataFrame({"x_fc_load": X["fc_load"], "y": X[cfg.TARGET],
                             "is_usable": X["is_usable"]}), []

    pick = daily.next_delivery_day
    now = pd.Timestamp("2026-11-22 10:30", tz=TZ)
    monkeypatch.setattr(daily, "next_delivery_day", lambda p: pick(p, now=now))
    monkeypatch.setattr(daily, "LOG_PATH", tmp_path / "log.csv")
    monkeypatch.setattr(daily, "CALIBRATION_PATH", tmp_path / "cal.json")
    monkeypatch.setattr(validate, "load_panel",
                        lambda full=False: panel.tz_convert("UTC"))
    monkeypatch.setattr(build, "build_reduced_features", features)
    monkeypatch.setattr(_Model, "value", value)
    monkeypatch.setattr(nhits, "NHiTSForecaster", _Model)
    return daily.produce_forecast(verbose=True)


def test_an_ordinary_day_is_forecast(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path)
    assert len(out) == 24 and out["y_pred"].notna().all()


def test_a_day_is_skipped_when_the_price_before_it_is_missing(
        monkeypatch, tmp_path, capsys):
    assert _run(monkeypatch, tmp_path, unpublished=["2026-11-22"]) is None
    assert "SMARD has not published" in capsys.readouterr().out


def test_an_empty_forecast_stops_the_run(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="the stated reason"):
        _run(monkeypatch, tmp_path, value=np.nan)


# -------------------------------------------------------------- calibration
def _log(days=60, correction=0.0, fitted="2026-09-01T00:00:00+00:00"):
    """A live log whose model is too narrow by a known amount."""
    rng = np.random.default_rng(0)
    t = pd.date_range("2026-10-01", periods=24 * days, freq="h", tz="UTC")
    pred = np.full(len(t), 100.0)
    log = pd.DataFrame({
        "issued_utc": (t - pd.Timedelta("1D")).map(lambda x: x.isoformat()),
        "delivery_hour_local": t, "model": daily.LIVE_MODEL, "y_pred": pred,
        "y_true": pred + rng.normal(0, 20, len(t))})
    for q in daily.QUANTILES:
        log[daily._qcol(q)] = pred + (q - 0.5) * 20 + correction
    current = {"model": daily.LIVE_MODEL, "fitted_utc": fitted,
               "deltas": {str(q): correction for q in daily.QUANTILES}}
    return log, current


def test_live_calibration_reaches_nominal_coverage():
    log, current = _log()
    d = daily.build_calibration_from_log(log, current)["deltas"]
    y = log["y_true"]
    before = ((y >= log["q10"]) & (y <= log["q90"])).mean()
    after = ((y >= log["q10"] + d["0.1"]) & (y <= log["q90"] + d["0.9"])).mean()
    assert before < 0.5
    assert after == pytest.approx(0.8, abs=0.01)


def test_a_correction_already_applied_is_removed_before_refitting():
    """
    Fitting on corrected quantiles finds nothing left to correct. That is why
    the live intervals went uncalibrated from September to December.
    """
    plain = daily.build_calibration_from_log(*_log(correction=0.0))
    shifted = daily.build_calibration_from_log(*_log(correction=7.0))
    for q in daily.QUANTILES:
        assert shifted["deltas"][str(q)] == pytest.approx(
            plain["deltas"][str(q)])
    assert shifted["history"][0]["deltas"]["0.5"] == 7.0


def test_calibration_needs_enough_days():
    with pytest.raises(ValueError, match="needed to calibrate"):
        daily.build_calibration_from_log(*_log(days=10))


# --------------------------------------------------------------------- page
def test_skill_leaves_out_days_that_follow_a_gap():
    t = pd.date_range("2026-10-01", periods=24 * 4, freq="h", tz=TZ)
    df = pd.DataFrame({"delivery_hour_local": t.tz_convert("UTC"),
                       "y_true": np.repeat([10.0, 20.0, 999.0, 40.0], 24)})
    df["y_pred"] = df["y_true"] + 5
    kept = df[t.day != 3]
    # Only day 2 has a day before it: naive error 10, model error 5.
    assert page.skill_vs_yesterday(kept) == pytest.approx(0.5)
