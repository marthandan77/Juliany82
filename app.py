from __future__ import annotations

import os
import sys

from flask import Flask, render_template_string, request

sys.path.insert(0, "src")
from juliany82.providers import fetch_alpaca_ung
from juliany82.rolling import generate_rolling_forecasts

app = Flask(__name__)

PAGE = """<!doctype html><title>UNG Range Desk</title>
<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;background:#0b1118;color:#e6edf3}button,select{padding:10px;margin:4px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #526a80;text-align:left}h1{color:#f4b942}.error{color:#ff8a8a}</style>
<h1>UNG Range Desk</h1><p>Alpaca-powered UNG forecast service</p>
<form><select name="feed"><option {% if feed=='iex' %}selected{% endif %}>iex</option><option {% if feed=='sip' %}selected{% endif %}>sip</option></select><button>Scan</button></form>
{% if error %}<p class="error">Forecast blocked: {{ error }}</p>{% endif %}
{% if price %}<h2>{{ price }}</h2><p>{{ status }}</p><table><tr>{% for h in headers %}<th>{{ h }}</th>{% endfor %}</tr>{% for row in rows %}<tr>{% for value in row %}<td>{{ value }}</td>{% endfor %}</tr>{% endfor %}</table>{% endif %}
"""


@app.get("/")
def home():
    feed = request.args.get("feed", "iex").lower()
    if feed not in {"iex", "sip"}:
        feed = "iex"
    missing = [name for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY") if not os.getenv(name, "").strip()]
    if missing:
        return render_template_string(
            PAGE, feed=feed, status=None, price=None, headers=[], rows=[],
            error="Missing Render environment variable(s): " + ", ".join(missing),
        )
    try:
        fetched = fetch_alpaca_ung(os.getenv("ALPACA_API_KEY", ""), os.getenv("ALPACA_SECRET_KEY", ""), feed=feed)
        forecasts = generate_rolling_forecasts(fetched.frame, context=None, model_names=("catboost", "bayesian_dynamic_selection"))
        frame = __import__("pandas").DataFrame(forecasts).tail(10).round(4)
        return render_template_string(PAGE, feed=feed, status=f"Alpaca {feed.upper()} · {len(fetched.frame):,} daily bars", price=f"UNG close: ${fetched.frame.iloc[-1]['close']:.2f} · session {fetched.frame.index[-1].date()}", headers=list(frame.columns), rows=frame.astype(str).values.tolist(), error=None)
    except Exception as exc:
        return render_template_string(PAGE, feed=feed, status=None, price=None, headers=[], rows=[], error=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "10000")))
