"""Point-in-time features and rolling five-session targets."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(
    ung: pd.DataFrame,
    henry_hub: pd.Series | pd.DataFrame | None = None,
    context: pd.DataFrame | None = None,
    outside_rth: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build features using data available on each UNG session only."""
    df = ung.copy().sort_index()
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    out = pd.DataFrame(index=df.index)
    for window in (1, 3, 5, 10, 20):
        out[f"return_{window}"] = close.pct_change(window)
    for window in (5, 10, 20):
        out[f"range_{window}"] = (high.rolling(window).max() - low.rolling(window).min()) / close
        out[f"realized_vol_{window}"] = close.pct_change().rolling(window).std() * np.sqrt(252)
    if "open" in df:
        op = df["open"].astype(float).clip(lower=1e-12)
        prev_close = close.shift(1).astype(float).clip(lower=1e-12)
        overnight = np.log(op / prev_close)
        open_close = np.log(close / op)
        log_high_open = np.log(high / op)
        log_low_open = np.log(low / op)
        rs = log_high_open * (log_high_open - open_close) + log_low_open * (log_low_open - open_close)
        for window in (5, 10, 20):
            k = 0.34 / (1.34 + (window + 1) / (window - 1))
            yz_variance = (
                overnight.rolling(window).var(ddof=1)
                + k * open_close.rolling(window).var(ddof=1)
                + (1 - k) * rs.rolling(window).mean()
            )
            out[f"yang_zhang_vol_{window}"] = np.sqrt(yz_variance.clip(lower=0) * 252)
    for window in (5, 10, 20, 50):
        ema = close.ewm(span=window, adjust=False).mean()
        out[f"price_vs_ema_{window}"] = close / ema - 1.0
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + gain / loss))
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    out["atr_14_pct"] = tr.rolling(14).mean() / close
    out["volume_ratio_20"] = volume / volume.rolling(20).mean()
    out["volume_zscore_20"] = (volume - volume.rolling(20).mean()) / volume.rolling(20).std()
    if outside_rth is not None and not outside_rth.empty:
        external = outside_rth.copy()
        external.index = pd.to_datetime(external.index).normalize()
        out = out.join(external, how="left")
    if henry_hub is not None:
        gas = henry_hub.squeeze().rename("henry_hub")
        # EIA daily history has no point-in-time publication stamp. Use only
        # the previous available observation to avoid same-session lookahead.
        gas = gas.reindex(out.index).ffill().shift(1)
        out["henry_hub"] = gas
        out["henry_hub_return_1"] = gas.pct_change()
        out["ung_gas_spread_1"] = out["return_1"] - out["henry_hub_return_1"]
    if context is not None:
        if "available_at" not in context.columns:
            raise ValueError("context must contain available_at")
        for column in (
            "storage_bcf", "storage_change_bcf", "storage_vs_5y_bcf",
            "storage_vs_year_ago_bcf", "managed_money_net_pct_oi",
            "producer_merchant_net_pct_oi",
        ):
            if column not in context:
                continue
            # Align each feed independently. A shared as-of join can replace an
            # EIA value with a CFTC row whose EIA field is null (and vice versa).
            available = context.sort_index()[["available_at", column]].dropna(
                subset=["available_at", column]
            ).copy()
            available["available_at"] = pd.to_datetime(
                available["available_at"], utc=True
            ).dt.tz_convert(None)
            available = available.sort_values("available_at", kind="stable").drop_duplicates(
                "available_at", keep="last"
            )
            left = pd.DataFrame({"session": pd.to_datetime(out.index)}).sort_values("session")
            merged = pd.merge_asof(
                left, available, left_on="session", right_on="available_at", direction="backward"
            )
            out[column] = merged[column].to_numpy()
    return out.replace([np.inf, -np.inf], np.nan)


def build_forward_targets(ung: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Create future targets; rows near the end remain NaN until outcomes mature."""
    if horizon not in (1, 2, 3, 4, 5):
        raise ValueError("horizon must be between 1 and 5")
    close = ung["close"]
    future_close = close.shift(-horizon)
    future_low = ung["low"].shift(-1).rolling(horizon, min_periods=horizon).min().shift(-(horizon - 1))
    future_high = ung["high"].shift(-1).rolling(horizon, min_periods=horizon).max().shift(-(horizon - 1))
    return pd.DataFrame({
        "forward_return": future_close / close - 1,
        "forward_low_return": future_low / close - 1,
        "forward_high_return": future_high / close - 1,
    }, index=ung.index)
