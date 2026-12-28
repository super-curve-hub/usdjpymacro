"""Private research only. Never write input or derived prices to output/."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ANCHOR = pd.Timestamp("2025-09-30")
START = pd.Timestamp("2021-01-01")
RATE = ["sofr_ois_2y_pct", "tona_ois_2y_pct"]
FIELDS = RATE + ["usdjpy"]
SCHEMA = FIELDS + ["date", "source", "observed_utc", "available_utc", "quality"]


def validate(raw, cutoff, source):
    if not set(SCHEMA).issubset(raw) or not source.strip() or source.strip().lower() in {
            "sample", "demo", "test", "synthetic", "unknown"}:
        raise ValueError("Missing schema or trusted source")
    if not raw.source.eq(source).all() or not raw.quality.eq("verified").all():
        raise ValueError("Source or quality mismatch")
    df = raw.copy()
    for k in ["observed_utc", "available_utc"]:
        if not df[k].astype(str).str.endswith("Z").all():
            raise ValueError("Use explicit UTC timestamps")
        df[k] = pd.to_datetime(df[k], utc=True, errors="raise")
    now = pd.Timestamp(cutoff).tz_convert("UTC")
    dates = pd.DatetimeIndex(pd.to_datetime(df.date, format="%Y-%m-%d"))
    if (dates.empty or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
            or (dates.dayofweek >= 5).any() or not (df.observed_utc.dt.strftime("%Y-%m-%d")==df.date).all()
            or (df.observed_utc > df.available_utc).any() or (df.available_utc > now).any()
            or not df.available_utc.is_monotonic_increasing or df.observed_utc.dt.time.nunique()!=1):
        raise ValueError("Non-common date, future release, duplicate or inconsistent cut")
    df.index = dates
    df = df.loc[START:].copy()
    if (ANCHOR not in df.index or df.index[0] > START + pd.Timedelta(days=10)
            or (now - df.available_utc.iloc[-1]).days > 5
            or (now - df.observed_utc.iloc[-1]).days > 5
            or df.index.to_series().diff().dt.days.max() > 10):
        raise ValueError("Missing anchor, stale or incomplete history")
    df[FIELDS] = df[FIELDS].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(df[FIELDS]).all().all() or not df.usdjpy.between(40,350).all()
            or not df[RATE[0]].between(-2,15).all() or not df[RATE[1]].between(-3,10).all()
            or df[RATE[0]].max() < 1):
        raise ValueError("Check units (percentage points), finite values and bounds")
    for k in FIELDS:
        if df[k].groupby(df[k].diff().ne(0).cumsum()).size().max() >= 10:
            raise ValueError("Frozen input")
    if len(df.loc[:ANCHOR]) < 1000 or len(df.loc[ANCHOR:]) < 61:
        raise ValueError("Insufficient coverage")
    if df.loc[:ANCHOR].available_utc.max() >= pd.Timestamp("2025-10-01",tz="UTC"):
        raise ValueError("Training data unavailable at cutoff")
    return df


def estimate(raw, cutoff, source):
    df = validate(raw, cutoff, source)
    spread = df[RATE[0]] - df[RATE[1]]
    x = spread.diff()
    y = np.log(df.usdjpy).diff()
    train = (df.index <= ANCHOR) & x.notna()
    test = df.index > ANCHOR
    if (x[train] @ x[train]) < 1e-10:
        raise ValueError("Degenerate spread")
    b = float((x[train] @ y[train]) / (x[train] @ x[train]))
    residual = y - b*x
    fv = df.usdjpy.loc[ANCHOR] * np.exp(b*(spread - spread.loc[ANCHOR]))
    out = pd.DataFrame(dict(spot=df.usdjpy, fair_value=fv, residual=residual,
                            log_gap=np.log(df.usdjpy / fv))).loc[test].copy()
    for h in [1,20,60]:
        baseline = residual[train].rolling(h).sum().dropna()
        if baseline.std(ddof=1) < 1e-12:
            raise ValueError("No residual variance")
        out[f"z{h}"] = (out.residual.rolling(h).sum()-baseline.mean()) / baseline.std(ddof=1)
    if not np.allclose(out.log_gap, out.residual.cumsum(), atol=1e-10):
        raise ArithmeticError("Anchor mismatch")
    denom = float(y[test] @ y[test])
    if denom < 1e-12:
        raise ValueError("No OOS variation")
    gap = out.spot - out.fair_value
    report = dict(status="RESEARCH_ONLY", source=source, as_of=str(out.index[-1].date()),
                  beta_per_percentage_point=b, n_train=int(train.sum()), n_oos=len(out),
                  daily_r2_vs_zero=1-float(out.residual @ out.residual)/denom,
                  daily_rmse_bp=float(np.sqrt((out.residual**2).mean())*1e4),
                  level_mae_jpy=float(gap.abs().mean()), level_rmse_jpy=float(np.sqrt((gap**2).mean())),
                  latest={k:float(v) for k,v in out.iloc[-1].items()})
    return report, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    for path in (args.csv, args.out):
        if path.resolve().is_relative_to(Path(__file__).resolve().parent):
            p.error("Keep research files outside the repository")
    report, daily = estimate(pd.read_csv(args.csv), pd.Timestamp.now(tz="UTC"), args.source)
    payload = json.dumps(report, allow_nan=False, indent=2)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (args.out/"report.json").write_text(payload)
    daily.to_csv(args.out/"daily.csv")
