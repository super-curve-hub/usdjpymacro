import os
import json
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from datetime import datetime, timezone, timedelta
from pathlib import Path


BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)

FRED_API_KEY = os.environ.get("FRED_API_KEY")


def fred_series(series_id: str) -> pd.Series:
    if not FRED_API_KEY:
        raise RuntimeError("FRED_API_KEY is not set.")

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "sort_order": "asc",
    }

    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()

    df = pd.DataFrame(r.json()["observations"])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    return df.dropna().set_index("date")["value"].sort_index()


def get_usdjpy_history() -> pd.Series:
    df = yf.download(
        "JPY=X",
        period="2y",
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise RuntimeError("USDJPY data download failed.")

    close = df["Close"].squeeze()
    close.name = "USDJPY"
    return close.dropna()


# The scheduled job publishes only unrestricted context. No sample OIS curve,
# no reconstructed market history, no implicit neutral score.
CONTEXT = {"USDJPY": "JPY=X", "US10Y_real_yield": "DFII10",
           "US2Y_treasury": "DGS2", "SOFR": "SOFR"}
BLOCKED = ("USD_2Y_OIS JPY_2Y_OIS OIS_spread USD_2Y2Y_forward JPY_2Y2Y_forward "
           "Forward_spread Rate_score Forward_score Macro_score beta fair_value "
           "residual_z20 residual_z60").split()


def score(series):
    sample = series.dropna().tail(252)
    if len(sample) < 30 or sample.std() <= 1e-12:
        return None
    return float((sample.iloc[-1] - sample.mean()) / sample.std())


def snapshot(now, fetch):
    row = dict.fromkeys(BLOCKED + ["Momentum_score", "Real_yield_score"])
    row.update(timestamp_jst=now.isoformat(), valuation_date=str(now.date()),
               Regime="WITHHELD", signal_valid=False, ois_status="UNVERIFIED",
               data_note="OIS inputs unverified. No regime or fair value. Context only.")
    for key, ticker in CONTEXT.items():
        row[key] = row[key + "_date"] = None
        row[key + "_status"] = "missing"
        try:
            s = fetch(ticker).dropna().sort_index()
            if not s.index.is_unique or not np.isfinite(s).all():
                continue
            if ticker == "JPY=X":
                s = s[(s.index.dayofweek < 5) & (s > 0)]
            else:
                s = s / 100
            day = s.index[-1].date()
            if day > now.date():
                continue
            row[key + "_date"] = str(day)
            if (now.date() - day).days > 5:
                row[key + "_status"] = "stale"
                continue
            row[key] = float(s.iloc[-1])
            row[key + "_status"] = "ok"
            if ticker == "JPY=X":
                row["Momentum_score"] = score(s.pct_change(20, fill_method=None))
            if ticker == "DFII10":
                row["Real_yield_score"] = score(s)
        except Exception as error:
            # Never log request URLs containing API credentials.
            print(ticker, type(error).__name__)
    return row


def publish(row, out):
    out.mkdir(exist_ok=True, parents=True)
    (out / "latest.json").write_text(json.dumps(row, indent=2, allow_nan=False)+"\n")
    pd.DataFrame([row]).to_csv(out / "latest.csv", index=False)
    fig = plt.figure(figsize=(8, 7), facecolor="#101923")
    def label(x, y, msg, size=15, color="#f2f6fa", align="left"):
        fig.text(x, y, msg, fontsize=size, color=color, ha=align)
    label(.07,.92,"SUPER CURVE   /   USDJPY",18,"#63c7ff")
    label(.07,.81,"Signal withheld",29,"#ffd275")
    label(.07,.74,"Unverified OIS inputs. No fair value or trading signal.",14)
    for i, (key, title) in enumerate(zip(CONTEXT, ["USDJPY","US 10Y real","US 2Y Treasury","SOFR"])):
        y = .60 - .12*i
        v = row[key]
        label(.07,y,title)
        label(.62,y,("—" if v is None else f"{v:.3f}" if not i else f"{v:.2%}"),17,"#63c7ff","right")
        label(.93,y,row[key+"_date"] if v is not None else row[key+"_status"],13,"#aabccd","right")
    label(.07,.08,"Context only    /    "+row["timestamp_jst"][:16]+" JST",13,"#aabccd")
    fig.savefig(out / "dashboard.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    now = datetime.now(timezone(timedelta(hours=9)))
    publish(snapshot(now, lambda t: get_usdjpy_history() if t == "JPY=X" else fred_series(t)), OUT)
