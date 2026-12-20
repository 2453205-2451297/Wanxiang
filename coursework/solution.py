"""Ridge PV-power model using irradiance and the previous day's power.

The previous-day feature is matched by timestamp, so each forecast point uses
measured power at the same local time exactly one day earlier. Ridge strength
remains fixed at the validated value because a small inner-window sweep was
unstable across seasons and worsened the outer rolling results.
"""

import numpy as np
import pandas as pd

RIDGE_ALPHA = 10.0
HORIZON = 96


def _one_site(frame, label):
    if "site" not in frame or frame["site"].nunique(dropna=False) != 1:
        raise ValueError(f"{label} must contain rows for exactly one site")
    return frame["site"].iloc[0]


def _sorted_unique_times(frame, label):
    times = pd.DatetimeIndex(pd.to_datetime(frame["time"], errors="raise"))
    if times.has_duplicates:
        raise ValueError(f"{label} contains duplicate timestamps")
    order = np.argsort(times.asi8, kind="stable")
    return times, order


def _check_capacity(frame, label):
    capacity = frame["capacity_mw"].to_numpy(dtype=float)
    if not np.isfinite(capacity).all() or np.any(capacity <= 0):
        raise ValueError(f"{label} must have finite, positive capacity_mw values")
    return capacity


def _design(ghi, previous_power):
    g = np.asarray(ghi, dtype=float) / 1000.0
    p = np.asarray(previous_power, dtype=float)
    if g.ndim != 1 or p.ndim != 1 or len(g) != len(p):
        raise ValueError("irradiance and lagged power must be matching 1-D arrays")
    return np.column_stack((g, g * g, p))


def _training_features(frame):
    times, order = _sorted_unique_times(frame, "training site")
    sorted_frame = frame.iloc[order].reset_index(drop=True)
    capacity = _check_capacity(sorted_frame, "training site")
    y = sorted_frame["power_mw"].to_numpy(dtype=float) / capacity
    lookup = pd.Series(y, index=times[order])
    previous_times = times[order] - pd.Timedelta(days=1)
    previous = lookup.reindex(previous_times).to_numpy(dtype=float)
    x = _design(sorted_frame["nwp_ghi"].to_numpy(dtype=float), previous)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    return x, y, valid


def _prediction_features(history, forecast):
    history_site = _one_site(history, "history")
    forecast_site = _one_site(forecast, "forecast")
    if history_site != forecast_site:
        raise ValueError("history and forecast must belong to the same site")
    if len(forecast) != HORIZON:
        raise ValueError(f"forecast must contain exactly {HORIZON} rows")

    history_required = {"time", "power_mw", "capacity_mw"}
    missing = history_required.difference(history.columns)
    if missing:
        raise ValueError(f"history is missing columns: {sorted(missing)}")
    forecast_required = {"time", "nwp_ghi", "capacity_mw"}
    missing = forecast_required.difference(forecast.columns)
    if missing:
        raise ValueError(f"forecast is missing columns: {sorted(missing)}")

    history_times, history_order = _sorted_unique_times(history, "history")
    forecast_times = pd.DatetimeIndex(
        pd.to_datetime(forecast["time"], errors="raise")
    )
    if forecast_times.has_duplicates:
        raise ValueError("forecast contains duplicate timestamps")
    if len(forecast_times) > 1:
        expected_step = pd.Timedelta(minutes=15).value
        if not np.all(np.diff(forecast_times.asi8) == expected_step):
            raise ValueError("forecast timestamps must form an increasing 15-minute grid")

    history_sorted = history.iloc[history_order]
    history_capacity = _check_capacity(history_sorted, "history")
    lagged_power = (
        history_sorted["power_mw"].to_numpy(dtype=float) / history_capacity
    )
    lookup = pd.Series(lagged_power, index=history_times[history_order])
    previous = lookup.reindex(forecast_times - pd.Timedelta(days=1)).to_numpy(dtype=float)
    if not np.isfinite(previous).all():
        raise ValueError(
            "history must contain finite measured power for each forecast time "
            "exactly one day earlier"
        )
    return previous


def fit(train):
    required = {"site", "time", "nwp_ghi", "power_mw", "capacity_mw"}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"training data is missing columns: {sorted(missing)}")
    if train.empty:
        raise ValueError("training data is empty")

    models = {}
    for site, frame in train.groupby("site", sort=False):
        x, y, valid = _training_features(frame)
        if int(valid.sum()) < x.shape[1]:
            raise ValueError(f"not enough valid lagged rows for site {site!r}")
        xv, yv = x[valid], y[valid]
        models[site] = np.linalg.solve(
            xv.T @ xv + RIDGE_ALPHA * np.eye(xv.shape[1]),
            xv.T @ yv,
        )
    if not models:
        raise ValueError("training data does not contain any sites")
    return models


def predict(models, history, forecast):
    previous = _prediction_features(history, forecast)
    site = forecast["site"].iloc[0]
    if site not in models:
        raise KeyError(f"unknown site {site!r}")
    capacity = _check_capacity(forecast, "forecast")
    x = _design(forecast["nwp_ghi"].to_numpy(dtype=float), previous)
    prediction = np.clip(x @ models[site], 0.0, 1.0) * capacity
    if prediction.shape != (HORIZON,) or not np.isfinite(prediction).all():
        raise ValueError(f"prediction must contain {HORIZON} finite values")
    return prediction
