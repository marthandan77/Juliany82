"""Gradio front end for the UNG forecast desk."""
from __future__ import annotations

import os
import sys

import gradio as gr
import pandas as pd

sys.path.insert(0, "src")

from juliany82.providers import fetch_alpaca_ung  # noqa: E402
from juliany82.rolling import generate_rolling_forecasts  # noqa: E402


def scan(feed: str):
    try:
        fetched = fetch_alpaca_ung(
            os.environ.get("ALPACA_API_KEY", "").strip(),
            os.environ.get("ALPACA_SECRET_KEY", "").strip(),
            feed=feed.lower(),
        )
        forecasts = generate_rolling_forecasts(
            fetched.frame, context=None,
            model_names=("catboost", "bayesian_dynamic_selection"),
        )
        latest = fetched.frame.iloc[-1]
        return (
            f"Alpaca {feed.upper()} connected · {len(fetched.frame):,} completed daily bars",
            f"${latest['close']:.2f} · session {fetched.frame.index[-1].date()}",
            pd.DataFrame(forecasts).tail(10),
        )
    except Exception as exc:
        return f"Forecast blocked: {type(exc).__name__}: {exc}", "No current price available", pd.DataFrame()


with gr.Blocks(title="UNG Range Desk") as demo:
    gr.Markdown("# UNG Range Desk\nAlpaca-powered daily range research terminal")
    with gr.Row():
        feed = gr.Dropdown(["iex", "sip"], value="iex", label="Alpaca data feed")
        scan_button = gr.Button("Scan", variant="primary")
    status = gr.Markdown("Ready. Configure Alpaca environment variables before scanning.")
    price = gr.Markdown()
    forecasts = gr.Dataframe(label="Latest forecasts", interactive=False)
    scan_button.click(scan, inputs=feed, outputs=[status, price, forecasts])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
