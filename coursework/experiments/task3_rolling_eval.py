"""Chronological rolling validation and feature ablation for Question 3."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

CUTOFFS = ["2025-05-01", "2025-08-01", "2025-11-01", "2025-11-30"]
VARIANTS = ["linear", "quadratic", "cubic", "temperature", "lagged_quadratic"]
HORIZON = 96
RIDGE_ALPHA = 10.0

def design(frame, kind, previous=None):
    g = frame["nwp_ghi"].to_numpy(dtype=float) / 1000.0
    t = (frame["nwp_temp"].to_numpy(dtype=float) - 20.0) / 15.0
    cols = {
        "linear": [g],
        "quadratic": [g, g * g],
        "cubic": [g, g * g, g * g * g],
        "temperature": [g, g * g, g * g * g, g * t, g * g * t],
    }.get(kind)
    if kind == "lagged_quadratic":
        if previous is None:
            raise ValueError("previous-day power is required")
        p = np.asarray(previous, dtype=float)
        cols = [g, g * g, p]
    return np.column_stack(cols)

def fit(train, kind, ridge=RIDGE_ALPHA):
    models = {}
    for site, raw in train.groupby("site"):
        frame = raw.sort_values("time").reset_index(drop=True)
        y = (frame["power_mw"] / frame["capacity_mw"]).to_numpy(dtype=float)
        previous = np.full(len(frame), np.nan)
        valid_time = np.zeros(len(frame), dtype=bool)
        if len(frame) > HORIZON:
            previous[HORIZON:] = y[:-HORIZON]
            times = pd.to_datetime(frame["time"])
            valid_time[HORIZON:] = (
                (times.iloc[HORIZON:].to_numpy() -
                 times.iloc[:-HORIZON].to_numpy())
                == np.timedelta64(1, "D")
            )
        if kind == "lagged_quadratic":
            valid = valid_time & np.isfinite(previous)
            x = design(frame, kind, previous)
        else:
            valid = np.ones(len(frame), dtype=bool)
            x = design(frame, kind)
        valid &= np.isfinite(x).all(axis=1) & np.isfinite(y)
        models[site] = np.linalg.solve(
            x[valid].T @ x[valid] + ridge * np.eye(x.shape[1]),
            x[valid].T @ y[valid],
        )
    return models

def predict(models, kind, site, forecast, history=None):
    cap = forecast["capacity_mw"].to_numpy(dtype=float)
    previous = None
    if kind == "lagged_quadratic":
        if history is None or len(history) < HORIZON:
            raise ValueError("history must contain 96 rows")
        previous = (
            history["power_mw"].to_numpy(dtype=float)[-HORIZON:]
            / history["capacity_mw"].to_numpy(dtype=float)[-HORIZON:]
        )
    return np.clip(design(forecast, kind, previous) @ models[site], 0.0, 1.0) * cap

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "train.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "rolling_results.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.data, parse_dates=["time"])
    rows = []
    for cutoff_text in CUTOFFS:
        cutoff = pd.Timestamp(cutoff_text)
        train = df[df.time < cutoff]
        models = {kind: fit(train, kind) for kind in VARIANTS}
        baseline = {}
        for site, frame in train.groupby("site"):
            x = frame.nwp_ghi.to_numpy(dtype=float) / 1000.0
            y = (frame.power_mw / frame.capacity_mw).to_numpy(dtype=float)
            baseline[site] = (x @ y) / (x @ x + 1.0)
        for site, future in df[df.time >= cutoff].groupby("site"):
            future = future.sort_values("time")
            for block in range(4):
                window = future.iloc[block * 768:(block + 1) * 768]
                if len(window) < 768:
                    continue
                history, forecast = window.iloc[:-96], window.iloc[-96:]
                actual = forecast.power_mw.to_numpy(dtype=float)
                capacity = forecast.capacity_mw.to_numpy(dtype=float)
                outputs = {
                    "seasonal_naive": history.power_mw.to_numpy(dtype=float)[-96:],
                    "baseline_linear": np.clip(
                        baseline[site] * forecast.nwp_ghi.to_numpy(dtype=float) / 1000.0,
                        0, 1,
                    ) * capacity,
                }
                for kind in VARIANTS:
                    outputs[kind] = predict(models[kind], kind, site, forecast, history)
                for name, prediction in outputs.items():
                    nmae = np.mean(np.abs(prediction - actual) / capacity) * 100.0
                    rows.append({
                        "cutoff": cutoff_text, "site": site, "block": block + 1,
                        "forecast_date": str(forecast.time.iloc[0].date()),
                        "model": name, "nmae_pct": nmae,
                    })
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print("Mean per-site nMAE over the four cutoffs")
    summary = result.groupby(["cutoff", "model"]).nmae_pct.mean().unstack("model")
    print(summary.round(5).to_string())
    print("All cutoff/site/block cases, equally weighted")
    print(result.groupby("model").nmae_pct.mean().sort_values().round(5).to_string())
    print("Wrote", args.out)

if __name__ == "__main__":
    main()