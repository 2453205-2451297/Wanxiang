"""Lagged quadratic ridge model for 96-step PV power forecasts.

Features use only information available at the prediction origin:
forecast irradiance, its square, and the previous day's measured power
at the same quarter-hour.
"""
import numpy as np
import pandas as pd

RIDGE_ALPHA = 10.0
HORIZON = 96

def _design(ghi, previous_power):
    g = np.asarray(ghi, dtype=float) / 1000.0
    p = np.asarray(previous_power, dtype=float)
    return np.column_stack((g, g * g, p))

def fit(train):
    models = {}
    required = {"site", "time", "nwp_ghi", "power_mw", "capacity_mw"}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    for site, raw in train.groupby("site", sort=False):
        frame = raw.sort_values("time").reset_index(drop=True)
        y = (frame["power_mw"].to_numpy(dtype=float)
             / frame["capacity_mw"].to_numpy(dtype=float))
        previous = np.full(len(frame), np.nan)
        if len(frame) > HORIZON:
            previous[HORIZON:] = y[:-HORIZON]
        times = pd.to_datetime(frame["time"])
        valid_time = np.zeros(len(frame), dtype=bool)
        if len(frame) > HORIZON:
            valid_time[HORIZON:] = (
                (times.iloc[HORIZON:].to_numpy() -
                 times.iloc[:-HORIZON].to_numpy())
                == np.timedelta64(1, "D")
            )
        valid = valid_time & np.isfinite(y)
        x = _design(frame["nwp_ghi"].to_numpy(), previous)
        valid &= np.isfinite(x).all(axis=1)
        if valid.sum() < 3:
            raise ValueError(f"not enough valid rows for site {site!r}")
        xv, yv = x[valid], y[valid]
        models[site] = np.linalg.solve(
            xv.T @ xv + RIDGE_ALPHA * np.eye(xv.shape[1]), xv.T @ yv
        )
    return models

def predict(models, history, forecast):
    if len(forecast) != HORIZON or len(history) < HORIZON:
        raise ValueError("history must contain 7 days and forecast must contain 96 rows")
    site = forecast["site"].iloc[0]
    if site not in models:
        raise KeyError(f"unknown site {site!r}")
    previous = (history["power_mw"].to_numpy(dtype=float)[-HORIZON:] / history["capacity_mw"].to_numpy(dtype=float)[-HORIZON:])
    capacity = forecast["capacity_mw"].to_numpy(dtype=float)
    fraction = _design(forecast["nwp_ghi"].to_numpy(), previous) @ models[site]
    prediction = np.clip(fraction, 0.0, 1.0) * capacity
    if prediction.shape != (HORIZON,) or not np.isfinite(prediction).all():
        raise ValueError("prediction must contain 96 finite values")
    return prediction