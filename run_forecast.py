"""Scheduled entry point for one validated rolling forecast run."""
import json
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from juliany82.ledger import ForecastLedger
from juliany82.providers import fetch_alpaca_ung_daily, fetch_alpaca_ung_intraday
from juliany82.outside_rth import build_current_outside_rth_snapshot, build_hourly_feature_history, outside_rth_frame
from juliany82.context_data import (
    combine_context_sources,
    fetch_cftc_positioning,
    fetch_eia_henry_hub_spot,
    fetch_eia_storage,
    archive_storage_snapshot,
)
from juliany82.feed_status import (
    describe_context_feed,
    describe_henry_hub_feed,
    describe_price_feed,
    unavailable_feed,
)
from juliany82.rolling import generate_rolling_forecasts


def main() -> None:
    fetched = fetch_alpaca_ung_daily()
    agreement = "UNG daily OHLCV fetched from Alpaca consolidated SIP."
    data_feeds = [
        describe_price_feed("Alpaca UNG daily SIP", fetched, "UNG OHLCV target and price features"),
    ]
    context = []
    context_status = {}
    henry_hub_snapshot = None
    feed_specs = (
        (
            "eia_storage",
            "EIA storage",
            fetch_eia_storage,
            ("storage_bcf", "storage_change_bcf", "storage_vs_5y_bcf", "storage_vs_year_ago_bcf"),
            "https://ir.eia.gov/ngs/wngsr.csv",
            "Availability uses the usual Thursday 10:30 a.m. Eastern release time; holiday schedule changes may differ. Retrieved normalized data vintages are archived from collection start. Older history may include later EIA revisions.",
        ),
        (
            "cftc_positioning",
            "CFTC natural-gas positioning",
            fetch_cftc_positioning,
            ("managed_money_net_pct_oi", "producer_merchant_net_pct_oi"),
            "https://www.cftc.gov/dea/futures/nat_gas_lf.htm",
            "Availability uses the collector's conservative report-date + 4 days, 21:00 UTC rule; the archive does not provide exact historical publication timestamps.",
        ),
    )
    for key, name, fetcher, value_columns, source_url, availability_note in feed_specs:
        try:
            frame = fetcher()
            if key == "eia_storage":
                archive_storage_snapshot(frame)
            context.append(frame)
            context_status[key] = "AVAILABLE"
            data_feeds.append(describe_context_feed(
                name, frame, value_columns=value_columns, availability_note=availability_note,
                source_url=source_url,
            ))
        except Exception as exc:
            context_status[key] = f"UNAVAILABLE: {type(exc).__name__}"
            data_feeds.append(unavailable_feed(name, f"Fetch or validation failed ({type(exc).__name__})."))
    try:
        henry_hub_snapshot = fetch_eia_henry_hub_spot()
        data_feeds.append(describe_henry_hub_feed(henry_hub_snapshot))
        henry_hub_history = getattr(henry_hub_snapshot, "history", None)
    except Exception as exc:
        henry_hub_snapshot = None
        henry_hub_history = None
        data_feeds.append(unavailable_feed(
            "EIA Henry Hub spot", f"Fetch or validation failed ({type(exc).__name__})."
        ))
    outside_features = None
    try:
        intraday = fetch_alpaca_ung_intraday()
        snapshot = build_current_outside_rth_snapshot(intraday.frame, fetched.frame)
        historical = build_hourly_feature_history(intraday.frame, fetched.frame)
        latest = outside_rth_frame([snapshot])
        outside_features = pd.concat([historical, latest]).sort_index()
        outside_features = outside_features[~outside_features.index.duplicated(keep="last")]
        data_feeds.append({
            "source": "Alpaca UNG latest 1-hour pre/post-market",
            "status": "AVAILABLE", "latest_observation": snapshot["target_session"],
            "latest_value": f"${snapshot['ung_premarket_latest_last_price']:.2f}",
            "available_at": snapshot["available_at"], "rows": len(intraday.frame),
            "role": "Pre/post-market ML features", "source_url": intraday.snapshot.source_url,
            "note": "Latest delayed Alpaca 1-hour extended-hours observation.",
        })
    except Exception as exc:
        data_feeds.append(unavailable_feed(
            "Alpaca UNG latest 1-hour pre/post-market",
            f"Fetch or validation failed ({type(exc).__name__}).",
        ))
    data_feeds.extend([
        unavailable_feed(
            "Market depth", "No depth feed is configured in the daily UNG collector.", status="NOT_CONNECTED"
        ),
        unavailable_feed(
            "Pipeline supply notices", "No pipeline notice pages are configured yet.",
            status="NOT_CONFIGURED",
        ),
    ])
    ledger = ForecastLedger()
    features_context = combine_context_sources(context)
    configured_models = ("catboost", "bayesian_dynamic_selection")
    # Score target sessions that completed after previous candidate forecasts.
    scored = ledger.score_matured(fetched.frame)
    rows = generate_rolling_forecasts(
        fetched.frame,
        henry_hub=henry_hub_history,
        context=features_context, outside_rth=outside_features, ledger=ledger,
        model_names=configured_models,
    )
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "trigger": "scheduled_run",
        "status": "READY" if len(context) >= 1 else "PROVISIONAL",
        "provider": fetched.snapshot.provider,
        "agreement": agreement,
        "context": context_status,
        "data_feeds": data_feeds,
        "latest_session": str(fetched.frame.index[-1].date()),
        "history_rows": len(fetched.frame),
        "forecasts": len(rows),
        "scored": scored,
        "ledger_forecasts": len(ledger.forecasts()),
        "ledger_outcomes": len(ledger.outcomes()),
    }
    Path("data/ledger").mkdir(parents=True, exist_ok=True)
    Path("data/ledger/latest-run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
