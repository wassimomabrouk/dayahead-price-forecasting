# Day-ahead electricity price forecasting, DE/LU

Every morning before the noon auction, this project forecasts the next day's
24 hourly electricity prices for Germany and Luxembourg. It uses only
information that has been published by then.

It started as a comparison of eight models on eight years of data. It became a
live system, and running it changed the conclusions.

**[See the latest forecast and the track record](https://wassimomabrouk.github.io/dayahead-price-forecasting)**

## Results at a glance

- **28% lower error than repeating yesterday's prices**, measured live from 13
  September to 31 December 2026. The held-out test had promised 27%.
- **97 forecasts, all committed before their auction and never altered.** The
  git history shows it.
- **The most accurate model could not run.** Five of its six inputs are
  published after the auction they were meant to inform.
- **Better accuracy earned a battery nothing over a full year**, but about 13%
  more than the naive rule in the live autumn and winter months.

---

## Live results

| | held-out year | live, Sep to Dec 2026 |
|---|---|---|
| model, MAE in EUR/MWh | 20.90 | 36.45 |
| repeating yesterday's price, MAE | 28.50 | 50.67 |
| error reduction | 27% | **28%** |

Prices were much more volatile in the live period, so both errors rose. The
model's advantage stayed the same. The live columns use the 88 days whose
previous day is also in the log. Over all 97 days the MAE is 35.64.

**Where it fails.** On 3 December prices reached 937 EUR/MWh and the model
expected 322 at most. It is also weaker at midday, with an MAE of 45 against
32 in other hours, because it cannot see how much sun is coming.

**The intervals were too narrow.** The 80% interval held 74% of outcomes. The
cause was a bug: the calibration had been fitted on predictions that were
already calibrated, so it corrected almost nothing. It is fixed for forecasts
issued from January 2027, and the figures here do not benefit from it.

Reproduce these numbers from the committed log, with no download:

```bash
python scripts/live_stats.py --until 2026-12-31
```

---

## Finding 1: the most accurate model cannot run

The best model used six published forecasts as inputs. Five of them (`fc_solar`,
`fc_wind_on`, `fc_wind_off`, `fc_gen_total` and `fc_residual`) appear on SMARD
only after the price is already public. On 11 September 2026 the wind and
solar forecasts for the next day arrived between 17:11 and 18:11, hours after
the noon auction. Only the load forecast usually comes in time.

A backtest cannot show this. In a historical table every value is present, and
nothing records when it arrived. It surfaced on the first attempt to forecast
a day that had not happened yet.

Rebuilt on past prices, the calendar and the load forecast, the model's MAE on
the same held-out hours goes from 18.33 to 19.95. That **8.8%** is the price of
a model that can actually run.

## Finding 2: accuracy and money are different things

A 1 MW / 2 MWh battery buys in the cheapest hours and sells in the dearest. I
fixed its rules in writing before computing any revenue.

| share of the best possible revenue | model | yesterday's prices |
|---|---|---|
| held-out year, 330 days | 89.0% | 89.0% |
| live, 88 days | **83.7%** | 74.0% |

Over the held-out year, a 16% lower error earned nothing extra. The battery
needs only the *ranking* of the hours, not the price level, and yesterday
ranks them almost as well.

The live months disagree. A likely reason is the season: in sunny months the
cheap and expensive hours barely move from day to day, while in winter wind
shifts them and a forecast helps. The held-out year shows the same pattern
from November to February. I made that split after seeing the live result, so
it is a hypothesis, not a proven effect.

---

## Held-out year

Twelve months, September 2025 to August 2026, opened once after the model and
its calibration were fixed.

| model | MAE | lower error than weekly naive |
|---|---|---|
| **N-HiTS, all inputs** | **23.45** | **32%** |
| daily naive | 28.01 | 19% |
| weekly naive | 34.49 | |

All three are scored on the same 7,920 hours. The model's figure includes
eighteen hours in February in which it diverged numerically. Without them its
MAE is 18.33. I kept 23.45 as the headline because it is what the code
produced when the test was opened.

## Eight predictions, five wrong

`DESIGN.md` fixed the metrics, the folds, the selection rule and eight
predictions before any model was fitted.

| | prediction | outcome |
|---|---|---|
| 12.1 | held-out error exceeds backtest error | confirmed |
| 12.2 | plain ARIMA will not beat the weekly naive | **refuted** |
| 12.3 | SARIMAX beats both baselines | confirmed |
| 12.4 | LightGBM beats SARIMAX | **refuted** |
| 12.5 | N-HiTS will not beat LightGBM | **refuted** |
| 12.6 | skill is lowest during the energy crisis | confirmed |
| 12.7 | gradient boosting quantiles under-cover in the tails | **refuted** |
| 12.8 | SARIMAX calibrates better than LightGBM | **refuted** |

The most instructive is 12.4. A tree cannot predict above the highest value it
was trained on, so in the 2022 crisis LightGBM stopped at 418.6 EUR/MWh while
prices reached 871. Predicting the difference from a naive forecast instead
removed most of the problem.

## What broke, and what it taught

Thirteen of the 110 live days have no forecast. Seven are missing because
SMARD had not published the previous day's prices, one because the load
forecast was late, and five because of my code or its hosting.

| problem | how it showed | fix |
|---|---|---|
| A failed prediction was saved as 24 empty rows | the job was green, the chart was blank | the job stops on any missing value |
| Two short data gaps added up to a refusal | every run of one day failed | the limit applies to the longest gap |
| Scheduled runs started hours late | forecasts missed the auction | an external trigger |
| An unpinned library changed overnight | code that worked the day before crashed | pinned versions |
| Calibration fitted on calibrated predictions | coverage stuck at 74% | fitted on the live record |
| Lag features used fixed 24-hour steps | 384 rows missing | calendar-day lags |
| N-HiTS stopped after each clock change | 9.6% of the held-out year without a forecast | history always advances |

The common thread is that the worst failures looked like success. Missing
forecasts make the sample smaller, not the score worse, so nothing looks wrong
until someone counts the rows.

---

## Reproducing it

Python 3.11 or later, run from the repository root.

```bash
pip install -e ".[models,dev]" "pandas==2.3.3" "neuralforecast==3.2.2"

python -m dayahead.cli ingest      # about 3,700 requests, cached and resumable
python -m dayahead.cli validate    # assemble and check the panel
python -m dayahead.cli features    # build and audit the feature matrix
python -m dayahead.cli backtest --models all   # 59 folds, several hours
python -m dayahead.cli conformal   # calibrate the intervals
python -m dayahead.cli select      # apply the selection rule
python -m dayahead.cli value       # battery valuation
python -m pytest                   # 117 tests
```

The scheduled job runs `ingest`, `validate`, `forecast` and `page`.

```
dayahead/
  data/            SMARD client, validation, panel assembly
  features/        feature construction and the gate closure filter
  models/          naive, ARIMA, SARIMA, SARIMAX, LightGBM, N-HiTS
  evaluation/      backtest, metrics, conformal calibration
  value/           battery valuation
  forecast/        daily run, track record, published page
scripts/           live statistics
tests/             117 tests
reports/           every result, committed
DESIGN.md          the specification, then every result in order
```

`DESIGN.md` was written before modelling. Results were added in order, and
sections that turned out wrong are marked with a pointer to the correction
rather than rewritten. Section 29 covers live operation and corrects several
earlier statements.

## Limitations

- The live record covers one autumn and early winter, not a full year.
- The system depends on a single price source. When SMARD is late, there is no
  forecast. A second source is the most useful next step.
- The battery is simplified: one cycle a day, no wear, no grid fees and no
  intraday trading. It compares forecasts and is not a profit estimate.
- The model has no view of wind or sun, so extreme days and midday price drops
  are its weak spots.

---

Built by Wassim Mabrouk. Data from Bundesnetzagentur SMARD under their terms
of use.
