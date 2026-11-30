# UNG Storage and Supply Research

Research application for daily UNG price features and rolling one-to-five-session forecasts. The initial focus is EIA storage tightness and natural-gas supply context. Forecasts are experimental and are not trade recommendations.

## Model status

The experimental forecast set is CatBoost plus Bayesian dynamic regression with dynamic variable selection. CatBoost fits nonlinear boosted trees. The Bayesian model uses a sequential spike-and-slab coefficient filter: coefficients can drift over time and feature inclusion probabilities update with each training observation. It is a scalable approximate Bayesian filter, not a full MCMC posterior. Neither model is presumed superior; compare the separate chronological scorecards before relying on either.

Each horizon forecasts the minimum low and maximum high across the next 1–5 sessions, plus the closing price on the horizon's target session. Scoring uses that same horizon window for realized low/high and the target-session close, so training targets and scorecard outcomes match. Outcomes are recorded once per forecast when the target session's bar is available.

Each newly issued forecast also stores per-feature contributions to its expected-close return: CatBoost SHAP values or Bayesian inclusion probability, effective coefficient, and contribution. These explain which inputs moved a particular model forecast; they do not establish which data source improves accuracy. The dashboard shows all-time and recent scorecard metrics, forecast/actual history, and the largest recent feature contributions. The range desk reports historical whole-horizon range coverage only after at least 30 matured forecasts for that model and horizon; this is empirical past coverage, not the probability a new range will hold.

## Current data

- **UNG daily OHLCV:** choose Nasdaq's public historical endpoint or Alpaca's authenticated historical bars before each scan. Alpaca defaults to the IEX feed; SIP can be selected when the account has access. Yahoo is not used.
- **EIA weekly working gas:** EIA API (with a free API key) or the official public workbook when no key is configured.
- **Storage features:** reported storage, week-over-week change, deviation from a trailing seasonal five-year comparison, and difference from the prior year's corresponding report week.
- **CFTC positioning:** optional secondary context, retained from the previous project.
- **Henry Hub spot:** daily EIA spot history, lagged one UNG session before inclusion as model context. It is a spot price, not the NYMEX futures curve.
- **Yang–Zhang volatility:** 5/10/20-session OHLC volatility estimates are included as range-width context features; they estimate volatility, not direction.
- **News:** cached seven-day GDELT UNG/natural-gas headlines are shown for research context only and are not model features.
- **Pipeline notices:** not connected yet. Public pipeline postings need a reviewed source list and format-specific collectors before they can be used as model inputs.

EIA estimates are subject to revision. A GitHub Actions collector saves normalized snapshots under `data/raw/eia_storage/` on weekdays after the normal report time, starting when this project is enabled. Earlier history from the API/workbook is the latest available vintage, not a complete archive of what was known at every past date. The forecasting run does not yet reconstruct its historical training features from archived vintages. Storage availability timestamps use the normal Thursday 10:30 a.m. Eastern release schedule; holiday changes can differ.

The current project does not yet ingest the complete NYMEX natural-gas futures curve or market expectations for each EIA storage release. A storage surprise feature cannot be built without a point-in-time expectation series. Do not treat a historical expectation collected later as if it were known before the report.

The desk uses the price provider selected for each scan (Nasdaq or Alpaca) for UNG OHLCV, and EIA for Henry Hub spot. It does not use Yahoo. Nasdaq's public UNG historical endpoint does not provide a free Henry Hub quote feed; no public free Nasdaq endpoint for US Henry Hub spot/futures is configured. GDELT headlines are cached for 15 minutes and may include irrelevant search matches; open the linked source before acting on a headline.

## Run locally

```powershell
python -m pip install -e .
streamlit run streamlit_app.py
```

Set `EIA_API_KEY` in the local environment for EIA's API. The key is optional; without it, the collector uses EIA's public workbook.

Run the scheduled-style collector with:

```powershell
$env:PYTHONPATH = "src"
python run_forecast.py
```

To archive storage manually without generating a forecast:

```powershell
$env:PYTHONPATH = "src"
python collect_storage.py
```

Forecast and outcome ledgers are stored under `data/ledger/`. Do not commit raw snapshots, local ledgers, or credentials.

### Durable free-tier ledger on Supabase

This repository can use the configured Supabase project for shared, persistent forecast, outcome, and latest-price snapshot records. Run the current `supabase/schema.sql` in the Supabase SQL Editor (again after schema changes; it uses `create table if not exists`). In Streamlit Community Cloud, add this under **App settings → Secrets**:

```toml
[supabase]
url = "https://majosloydqiwmsesgikg.supabase.co"
service_role_key = "YOUR_SERVER_SIDE_SERVICE_ROLE_KEY"

[alpaca]
api_key = "YOUR_ALPACA_API_KEY"
secret_key = "YOUR_ALPACA_SECRET_KEY"
feed = "iex"
```

Alpaca is called when it is selected for a scan. Keep these keys in Streamlit's server-side Secrets, never in the repository or browser code. The default `iex` feed is suitable for accounts without SIP entitlement; set `feed = "sip"` only if the account has SIP access. The app requests daily bars and uses the same returned history for the displayed close and forecast inputs.

Each successful scan upserts the latest completed UNG daily close and its session date, provider, and fetch time to `market_snapshots`. The app loads that snapshot when a session starts and labels it with its data date and retrieval time. If a refresh fails, it marks the stored value as the last successful close instead of implying it was refreshed. The snapshot is still an end-of-day close, not a live quote.

For scheduled runs, set `SUPABASE_SERVICE_ROLE_KEY` as a GitHub Actions secret; `SUPABASE_URL` defaults to the project URL above. Keep the service-role key secret and only use it in server-side code. If the key is absent, the app deliberately falls back to local JSONL and shows a warning because hosted local files are not durable. The Supabase Free plan currently provides 500 MB of database storage, may pause projects after a week of low activity, and does not include automatic backups; export the ledger periodically and remain within free-plan limits.

## Planned data work

1. Compare the storage features against price-only candidates using chronological out-of-sample forecasts.
2. Add a pre-release storage expectation series only if a reliable free historical source is identified and archived point in time.
3. Evaluate a small set of relevant pipeline EBB notices, storing notice text and posting/effective times before attempting to convert notices into numerical supply-loss estimates.
4. Compare CatBoost and Bayesian dynamic selection on the same chronological splits, reviewing forecast error, calibration, inclusion stability, and sensitivity to feature availability.
5. Add point-in-time walk-forward feature-removal comparisons to estimate whether each input improves out-of-sample scorecard results. Historical EIA revisions are not fully reconstructed in training data yet, so do not claim past feature lift from revised historical inputs.

## Models

- **CatBoost:** independent regressors estimate the expected return and 10th/90th percentile return ranges.
- **Bayesian dynamic selection:** time-varying regression coefficients are updated sequentially; per-feature inclusion probabilities adapt from predictive evidence. The current implementation is an approximate diagonal spike-and-slab filter, so correlated inputs can share or obscure importance. Review inclusion stability and chronological forecast performance before interpreting feature weights.
