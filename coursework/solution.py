"""Quadratic irradiance regression for 96-step PV power forecasts.

The model adds a quadratic forecast-irradiance term to the original
through-origin ridge baseline. It is fitted on train only and uses the
forecast available at the prediction origin.
"""
import numpy as np

RIDGE_ALPHA = 10.0

def _design(frame):
    ghi = frame.nwp_ghi.to_numpy(dtype=float) / 1000.0
    return np.column_stack((ghi, ghi * ghi))

def fit(train):
    models = {}
    for site, frame in train.groupby("site"):
        x = _design(frame)
        y = (frame.power_mw / frame.capacity_mw).to_numpy(dtype=float)
        models[site] = np.linalg.solve(
            x.T @ x + RIDGE_ALPHA * np.eye(x.shape[1]), x.T @ y
        )
    return models

def predict(models, history, forecast):
    site = forecast.site.iloc[0]
    capacity = forecast.capacity_mw.to_numpy(dtype=float)
    fraction = _design(forecast) @ models[site]
    return np.clip(fraction, 0.0, 1.0) * capacity
