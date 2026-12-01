"""Point-in-time features from Alpaca's UNG one-minute SIP bars."""
from __future__ import annotations

from datetime import datetime, time
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from .contracts import DataValidationError


ET = ZoneInfo("America/New_York")
OUTSIDE_RTH_COLUMNS = (
    "ung_after_hours_return", "ung_after_hours_range_pct", "ung_after_hours_volume_ratio",
    "ung_premarket_mid_return", "ung_premarket_mid_range_pct", "ung_premarket_mid_volume_ratio",
    "ung_premarket_1h_return", "ung_premarket_1h_range_pct", "ung_premarket_1h_volume_ratio",
    "ung_premarket_latest_return", "ung_premarket_latest_range_pct", "ung_premarket_latest_volume_ratio",
    "ung_hourly_latest_return", "ung_hourly_latest_range_pct", "ung_hourly_latest_volume_ratio",
)


def build_current_outside_rth_snapshot(
    intraday: pd.DataFrame, daily_ung: pd.DataFrame, *, now: datetime | None = None,
) -> dict[str, Any]:
    """Build a latest-available extended-hours snapshot from delayed data.

    The output is indexed to the previous completed UNG RTH session because the
    normal forecast targets the current session as horizon one. Alpaca supplies
    consolidated SIP OHLCV bars, not quote spreads or order-book depth here.
    """
    now_et = (now or datetime.now(ET)).astimezone(ET)
    snapshot_slot = "latest"
    cutoff_time = (now_et - pd.Timedelta(minutes=16)).time()
    cutoff = pd.Timestamp(now_et - pd.Timedelta(minutes=16))
    if intraday.empty or not isinstance(intraday.index, pd.DatetimeIndex) or intraday.index.tz is None:
        raise DataValidationError("Alpaca intraday frame must have timezone-aware timestamps")

    local_index = intraday.index.tz_convert(ET)
    local = intraday.copy()
    local.index = local_index
    target_date = now_et.date()
    current_pre = local.loc[
        (local.index.date == target_date)
        & (local.index.time >= time(4, 0))
        & ((local.index.time < time(9, 30)) | (local.index.time >= time(16, 0)))
        & (local.index < cutoff)
    ]
    if current_pre.empty:
        available_extended = local.loc[
            (local.index.time >= time(4, 0))
            & ((local.index.time < time(9, 30)) | (local.index.time >= time(16, 0)))
            & (local.index < cutoff)
        ]
        if available_extended.empty:
            raise DataValidationError("no Alpaca extended-hours bars are available yet")
        target_date = available_extended.index[-1].date()
        current_pre = available_extended.loc[available_extended.index.date == target_date]
    # Alpaca SIP is delayed. The latest returned bar is the authoritative
    # observation for this scan; do not reject it using a second fixed clock.

    daily = daily_ung.copy()
    if daily.index.tz is not None:
        daily.index = daily.index.tz_convert(ET).tz_localize(None)
    daily.index = daily.index.normalize()
    daily = daily.sort_index()
    prior_sessions = daily.index[daily.index.date < target_date]
    if len(prior_sessions) == 0:
        raise DataValidationError("no completed UNG RTH close precedes the current premarket")
    origin = prior_sessions[-1]
    reference_close = float(daily.loc[origin, "close"])
    if reference_close <= 0:
        raise DataValidationError("previous RTH close is invalid")

    def session_bars(session_date, start: time, end: time) -> pd.DataFrame:
        return local.loc[
            (local.index.date == session_date)
            & (local.index.time >= start)
            & (local.index.time < end)
        ]

    previous_post = session_bars(origin.date(), time(16, 0), time(20, 0))
    previous_pre_sessions: list[float] = []
    prior_dates = sorted({stamp.date() for stamp in local.index if stamp.date() < target_date})
    for session_date in prior_dates[-5:]:
        bars = session_bars(session_date, time(4, 0), cutoff_time)
        if not bars.empty:
            previous_pre_sessions.append(float(bars["volume"].sum()))
    post_volumes = []
    for session_date in [day for day in prior_dates if day < origin.date()][-5:]:
        bars = session_bars(session_date, time(16, 0), time(20, 0))
        if not bars.empty:
            post_volumes.append(float(bars["volume"].sum()))

    current_pre_volume = float(current_pre["volume"].sum())
    prior_pre_volume = median(previous_pre_sessions) if previous_pre_sessions else float("nan")
    current_post_volume = float(previous_post["volume"].sum()) if not previous_post.empty else float("nan")
    prior_post = [value for value in post_volumes if value > 0]
    prior_post_volume = median(prior_post) if prior_post else float("nan")
    last_pre_price = float(current_pre["close"].iloc[-1])
    slot_prefix = "latest"
    latest_return = last_pre_price / reference_close - 1.0
    latest_range = (float(current_pre["high"].max()) - float(current_pre["low"].min())) / reference_close
    latest_volume = current_pre_volume / prior_pre_volume if prior_pre_volume > 0 else None
    hourly_latest_return = None
    hourly_latest_range = None
    hourly_latest_volume = None
    if len(current_pre) >= 2:
        previous_hour = current_pre.iloc[-2]
        latest_hour = current_pre.iloc[-1]
        hourly_latest_return = float(latest_hour["close"]) / float(previous_hour["close"]) - 1.0
        hourly_latest_range = (float(latest_hour["high"]) - float(latest_hour["low"])) / reference_close
        hourly_latest_volume = float(latest_hour["volume"]) / max(float(previous_hour["volume"]), 1e-12)
    values = {
        "origin_session": origin.date().isoformat(),
        "target_session": target_date.isoformat(),
        "snapshot_slot": snapshot_slot,
        "available_at": min(current_pre.index[-1] + pd.Timedelta(minutes=1), cutoff).isoformat(),
        "source": "alpaca_sip_1h_extended",
        f"ung_premarket_{slot_prefix}_last_price": last_pre_price,
        "ung_after_hours_last_price": float(previous_post["close"].iloc[-1]) if not previous_post.empty else None,
        f"ung_premarket_{slot_prefix}_return": last_pre_price / reference_close - 1.0,
        f"ung_premarket_{slot_prefix}_range_pct": (float(current_pre["high"].max()) - float(current_pre["low"].min())) / reference_close,
        f"ung_premarket_{slot_prefix}_volume_ratio": current_pre_volume / prior_pre_volume if prior_pre_volume > 0 else None,
        "ung_hourly_latest_return": hourly_latest_return,
        "ung_hourly_latest_range_pct": hourly_latest_range,
        "ung_hourly_latest_volume_ratio": hourly_latest_volume,
        # Retain the old names as aliases so existing ML formulas keep working.
        "ung_premarket_mid_return": latest_return,
        "ung_premarket_mid_range_pct": latest_range,
        "ung_premarket_mid_volume_ratio": latest_volume,
        "ung_premarket_1h_return": latest_return,
        "ung_premarket_1h_range_pct": latest_range,
        "ung_premarket_1h_volume_ratio": latest_volume,
        "ung_after_hours_return": float(previous_post["close"].iloc[-1]) / reference_close - 1.0 if not previous_post.empty else None,
        "ung_after_hours_range_pct": (float(previous_post["high"].max()) - float(previous_post["low"].min())) / reference_close if not previous_post.empty else None,
        "ung_after_hours_volume_ratio": current_post_volume / prior_post_volume if not previous_post.empty and prior_post_volume > 0 else None,
    }
    return values


def outside_rth_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert persisted snapshots into numeric features indexed by origin session."""
    if not records:
        return pd.DataFrame(columns=list(OUTSIDE_RTH_COLUMNS), index=pd.DatetimeIndex([], name="session"))
    merged: dict[pd.Timestamp, dict[str, Any]] = {}
    for record in sorted(records, key=lambda row: str(row.get("available_at", ""))):
        if record.get("source") not in {"alpaca_sip_1m_extended", "alpaca_sip_1h_extended"}:
            continue
        origin = pd.Timestamp(record["origin_session"]).normalize()
        row = merged.setdefault(origin, {})
        for column in OUTSIDE_RTH_COLUMNS:
            if record.get(column) is not None:
                row[column] = record[column]
    frame = pd.DataFrame.from_dict(merged, orient="index")
    frame.index = pd.DatetimeIndex(frame.index, name="session")
    for column in OUTSIDE_RTH_COLUMNS:
        if column not in frame:
            frame[column] = float("nan")
    return frame[list(OUTSIDE_RTH_COLUMNS)].apply(pd.to_numeric, errors="coerce").sort_index()


def build_hourly_feature_history(intraday: pd.DataFrame, daily_ung: pd.DataFrame) -> pd.DataFrame:
    """Build historical point-in-time hourly/extended-hours features.

    Each row is indexed by the next regular-session origin and uses only the
    prior session's extended-hours bars, so the model never sees later data.
    """
    if intraday.empty or intraday.index.tz is None:
        return pd.DataFrame(columns=list(OUTSIDE_RTH_COLUMNS))
    local = intraday.copy()
    local.index = local.index.tz_convert(ET)
    daily = daily_ung.copy()
    if daily.index.tz is not None:
        daily.index = daily.index.tz_convert(ET).tz_localize(None)
    daily.index = daily.index.normalize()
    rows = []
    dates = sorted({stamp.date() for stamp in local.index})
    for session_date in dates:
        prior = local.loc[
            (local.index.date == session_date)
            & (((local.index.time >= time(4, 0)) & (local.index.time < time(9, 30)))
               | ((local.index.time >= time(16, 0)) & (local.index.time < time(20, 0))))
        ]
        if prior.empty:
            continue
        prior_daily = daily.loc[daily.index.date < session_date]
        if prior_daily.empty:
            continue
        reference = float(prior_daily.iloc[-1]["close"])
        if reference <= 0:
            continue
        latest = prior.iloc[-1]
        previous = prior.iloc[-2] if len(prior) > 1 else latest
        row = {
            "ung_premarket_latest_return": float(latest["close"]) / reference - 1.0,
            "ung_premarket_latest_range_pct": (float(prior["high"].max()) - float(prior["low"].min())) / reference,
            "ung_premarket_latest_volume_ratio": float(latest["volume"]) / max(float(previous["volume"]), 1e-12),
            "ung_hourly_latest_return": float(latest["close"]) / max(float(previous["close"]), 1e-12) - 1.0,
            "ung_hourly_latest_range_pct": (float(latest["high"]) - float(latest["low"])) / reference,
            "ung_hourly_latest_volume_ratio": float(latest["volume"]) / max(float(previous["volume"]), 1e-12),
            "ung_after_hours_return": float(latest["close"]) / reference - 1.0,
            "ung_after_hours_range_pct": (float(prior["high"].max()) - float(prior["low"].min())) / reference,
            "ung_after_hours_volume_ratio": float(prior["volume"].sum()) / max(float(previous["volume"]), 1e-12),
        }
        rows.append((pd.Timestamp(session_date), row))
    if not rows:
        return pd.DataFrame(columns=list(OUTSIDE_RTH_COLUMNS))
    result = pd.DataFrame({index: row for index, row in rows}).T
    result.index.name = "session"
    for column in OUTSIDE_RTH_COLUMNS:
        if column not in result:
            result[column] = float("nan")
    return result[list(OUTSIDE_RTH_COLUMNS)].apply(pd.to_numeric, errors="coerce").sort_index()
